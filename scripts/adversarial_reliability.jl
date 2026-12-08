#=
    "Interpreting adversarial evidence in risk-based assurance of complex models"

    Accompanying Julia code for the worked example (Section 5 of the paper):
    robustness versus reliability of two competing models

    Domenic Di Francesco, PhD, CEng (MIMechE)
=#

#=
Two competing models screen the same data. A gradient search for failures, is applied to both.

Performance is put on one outcome scale: the sizing error the model can absorb on that demand before it fails. 
A margin of zero or less is a failure. That failure region is the same for any model. 

* A lower robustness margin can be associated with a higher reliability.

* An adversarial result says something about reliability only through the quality of the search.

This is a constructed illustration, not a benchmark.

=#

#= ***************************************************************************
Loading libraries
*************************************************************************** =#

# For describing and training the models, and for gradients
using Flux
# For describing probabilistic models
using Distributions, Random, Statistics
# For working with data
using CSV, DataFrames
# For presenting results
using PrettyTables, Printf

# Where the outputs are written
const OUT  = normpath(joinpath(@__DIR__, "..", "outputs"))
const PLOT = joinpath(OUT, "plot_data")
mkpath(PLOT)


const SEED_A = 231123; const SEED_B = 250325

# one seed => several named seeds - inspired by jax.random.split()
function split_seed(seed::Int, vars::Symbol...)
    # parent prng ensures reproducible generated seeds
    parent_prng = Xoshiro(seed)
    # one (ordered) reproducible seed per variable
    return map(_ -> rand(parent_prng, UInt32) |> Int, vars) |> NamedTuple{vars}
end

const VARS = (:demands, :weights, :batches, :monte_carlo, :search_starts, :detection_check, :margins)

const SEEDS_A = split_seed(SEED_A, VARS...); const SEEDS_B = split_seed(SEED_B, VARS..., :extra_error)

#= ***************************************************************************
The system (Figure 2 of the paper)
*************************************************************************** =#

#=
State        y = +1 (critical defect) or -1 (benign)
Sensor       o = y * MU + x_o, two measured features of the indication
Disturbance  x_o = SIGMA .* u with u ~ N(0, I): sizing error. This is the
             operational distribution D. Feature 1 is a coarse measurement and
             feature 2 a precise one, so the two have very different scales.
Model        a small neural network returning a logit; logit > 0 rejects the
             indication as critical, logit < 0 accepts it as benign.
=#

const MU    = Float32[2.0, 0.25]   # signature of a critical defect (benign is -MU)
const SIGMA = Float32[1.0, 0.10]   # standard deviation of sizing error per feature
const XBAR  = MU                   # reference input: a critical defect measured without error

# The sensor: the observation of state(s) y with standard normal sizing errors u

observe(y, u) = MU .* y' .+ SIGMA .* u

# Draw n demands (observations and their states) from the operational distribution

function sample_demands(n::Int; prng)
    y = rand(prng, Float32[-1, 1], n)
    x = observe(y, randn(prng, Float32, 2, n))
    return x, y
end

#= ***************************************************************************
Failure mode and outcome scale
*************************************************************************** =#

#=
Specification psi: a critical defect is rejected. Failure is a false accept.

Outcome scale: the margin of a demand is the smallest further sizing error
that would make the model accept the critical defect. It is in measurement
units, so it means the same for any model, and so does the failure region:
a margin of zero or less. The margin is computed by the adversarial method.

The model itself returns a logit, which is positive when psi is satisfied and
negative at a failure. It is written over the sizing error in two units:
  delta  measurement units, in which margins are reported
  u      standard deviations of the sizing error, in which D is the unit Gaussian
=#

logit_raw(m) = δ -> vec(m(XBAR .+ δ))
logit_std(m) = u -> vec(m(XBAR .+ SIGMA .* u))

#= ***************************************************************************
Two competing models
*************************************************************************** =#

#=
Model A  two hidden layers of 16 ReLU units, trained on 8000 demands measured
         as they are in operation.
Model B  one hidden layer of 32 tanh units, trained on 8000 other demands,
         measured less precisely: every measurement carries an extra error of
         standard deviation EXTRA_ERROR_B in each feature.
=#

network_a(prng) =
    Chain(Dense(2 => 16, relu; init = Flux.glorot_uniform(prng)),
          Dense(16 => 16, relu; init = Flux.glorot_uniform(prng)),
          Dense(16 => 1; init = Flux.glorot_uniform(prng)))

network_b(prng) =
    Chain(Dense(2 => 32, tanh; init = Flux.glorot_uniform(prng)),
          Dense(32 => 1; init = Flux.glorot_uniform(prng)))

const EXTRA_ERROR_B = 0.5f0

# Binary cross-entropy of a model's logits, for states y = ±1

bce(m, x, y) = Flux.logitbinarycrossentropy(vec(m(x)), (y .+ 1) ./ 2)

# Train a model on observations x and states y

function train(m, x, y; seed::Int, epochs::Int = 60, batch::Int = 200)
    opt = Flux.setup(Adam(3f-3), m)
    order = Xoshiro(seed)
    for _ ∈ 1:epochs, idx ∈ Iterators.partition(randperm(order, length(y)), batch)
        Flux.update!(opt, m, Flux.gradient(mm -> bce(mm, x[:, idx], y[idx]), m)[1])
    end
    return m
end

# Model A: demands measured as in operation

function train_model_a(seeds = SEEDS_A)
    model = sample_demands(8000; prng = Xoshiro(seeds.demands)) |>
        ((x, y),) -> train(network_a(Xoshiro(seeds.weights)), x, y; seed = seeds.batches)
    return model
end

# Model B: other demands, each measurement carrying the extra error

function train_model_b(seeds = SEEDS_B)
    model = sample_demands(8000; prng = Xoshiro(seeds.demands)) |>
        ((x, y),) -> (x .+ EXTRA_ERROR_B .* randn(Xoshiro(seeds.extra_error), Float32, size(x)), y) |>
        ((x, y),) -> train(network_b(Xoshiro(seeds.weights)), x, y; seed = seeds.batches)
    return model
end

#= ***************************************************************************
The adversarial method: a gradient search for failures (Section 3.2)
*************************************************************************** =#

# Column-wise helpers: length, unit direction, and projection onto a ball of radius r

colnorm(z) = sqrt.(sum(abs2, z; dims = 1))
unitcols(g) = g ./ (colnorm(g) .+ 1f-12)
project_ball(z, r) = z .* min.(1f0, r ./ (colnorm(z) .+ 1f-12))

#=
Falsification (Equation 7). From each column of z0, descend the logit h for a
fixed number of steps without moving further than r from the start. r is one
reach for every start, or a row with one reach per start. Returns which starts
reached a failure, and the step from each start to the failure it reached.
=#

function search(h, z0, r; steps::Int = 40)
    d, step, found = zero(z0), zero(z0), h(z0) .< 0
    α = 2.5f0 .* r ./ steps
    for _ ∈ 1:steps
        g = Flux.gradient(dd -> sum(h(z0 .+ dd)), d)[1]
        d = project_ball(d .- α .* unitcols(g), r)
        new = (h(z0 .+ d) .< 0) .& .!found
        step[:, new] .= d[:, new]
        found .|= new
    end
    return found, step
end

#=
Nearest failure to each column of z0 (Equation 9), by bisection on the reach of
the search. Its distance is the margin of that input, and at the reference
input it is the robustness margin rho_x. It is an upper bound: a search that
reaches no failure proves nothing.
=#

function nearest_failure(h, z0; rmax::Float32 = 8f0, iters::Int = 16)
    found, step = search(h, z0, rmax)
    lo = zeros(Float32, 1, size(z0, 2))
    hi = ifelse.(found', colnorm(step), Inf32)
    for _ ∈ 1:iters
        mid = ifelse.(isfinite.(hi), (lo .+ hi) ./ 2, rmax)
        found, d = search(h, z0, mid)
        step = ifelse.(found', d, step)
        hi = ifelse.(found', min.(hi, colnorm(d)), hi)
        lo = ifelse.(found', lo, mid)
    end
    return vec(hi), step
end

#=
The outcome scale. Signed margin of each demand in z: the distance to its
nearest failure or, for a demand that is already a failure, minus the distance
to its nearest success.
=#

function demand_margins(h, z)
    side = ifelse.(h(z) .< 0, -1f0, 1f0)
    margins = nearest_failure(x -> side .* h(x), z) |>
        first |>
        distance -> side .* distance
    return margins
end

#= ***************************************************************************
Reliability (Section 3.4)
*************************************************************************** =#

#=
p_fail is the probability of a false accept when a critical defect is
presented: a probability of failure on demand. Direct Monte Carlo (Equation 2)
with a Clopper-Pearson 95% interval. It uses no search, so it is the reference
against which the search results are judged.
=#

function direct_mc(h, u)
    n, k = size(u, 2), count(<(0), h(u))
    lo = k == 0 ? 0.0 : quantile(Beta(k, n - k + 1), 0.025)
    hi = k == n ? 1.0 : quantile(Beta(k + 1, n - k), 0.975)
    return (; p = k / n, lo, hi, k, n)
end

#= ***************************************************************************
Search power: from a search result to a likelihood (Section 5.3, Equations 16 and 17)
*************************************************************************** =#

#=
The search: STARTS (N_s in the paper) demands are sampled from D, and from each
one the gradient search looks for a failure within a reach of w standard
deviations of sizing error. The result is k, the number of starts that reached
a failure. The power of the search is its number of starts and its reach. The
reach, w in the paper, is the argument c in the code.

A start reaches a failure when the margin of its demand, in standard
deviations, is less than w: the search counts the demands within w of the
failure region, where random testing counts the demands inside it. If the
boundary of the failure domain is flat in standard deviation units and the
search reaches every failure within w, the chance of that is Equation 16,

    g_w(p) = Phi(Phi^-1(p) + w)

and k is binomial, which gives the posterior of Equation 17. With w = 0 the
search is random testing and g = p. As w grows g tends to 1 for any p > 0.
Those are the two cases given in Section 4.1, where Equation 14 is the case
k > 0 (a failure is found) against k = 0, with pi(p) = 1 - (1 - g_w(p))^STARTS.
Neither condition is guaranteed, so g_w(p) is also measured (detection_check).
=#

const STARTS  = 200
const REACHES = 0:0.5:2 |> collect .|> Float32

# Equation 16: the chance that one start reaches a failure, for a probability of failure p and a reach c

detection(p, c) = cdf(Normal(), quantile(Normal(), p) + c)

#=
Equation 17: the assessor's uncertainty in p_fail is held on a grid, log-uniform
a priori, and updated on k failures reached from n starts by a search of reach c.
=#

const LOG10_P = range(-6, -0.01; length = 1200)
const P_GRID  = 10 .^ LOG10_P

function update_on_search(k::Int, n::Int, c)
    posterior = pdf.(Binomial.(n, detection.(P_GRID, c)), k) |>
        w -> w ./ sum(w)
    return posterior
end

# A quantile of a posterior on the grid, and its median with a 90% credible interval

grid_quantile(w, q) = P_GRID[findfirst(>=(q), cumsum(w))]
interval90(w) = (; lo = grid_quantile(w, 0.05), mid = grid_quantile(w, 0.5), hi = grid_quantile(w, 0.95))

#=
The search at every reach, from the same starts. Each result is updated twice:
with the likelihood for the reach that was used, and as if the search had been
random testing (c = 0), which ignores its power.
=#

function search_evidence(hu, u)
    n = size(u, 2)
    evidence = map(REACHES) do c
        k = search(hu, u, c) |> first |> count
        (; c, k, n,
           translated = update_on_search(k, n, c) |> interval90,
           as_random  = update_on_search(k, n, 0) |> interval90)
    end
    return evidence
end

#=
The chance that one start reaches a failure, measured on many starts, against
the value predicted from the probability of failure p.
=#

function detection_check(hu, u, p)
    check = map(REACHES) do c
        (; c, measured = search(hu, u, c) |> first |> mean, predicted = detection(p, c))
    end
    return check
end

#= ***************************************************************************
Assessment of one trained model
*************************************************************************** =#

const N_DEMANDS = 10^5

# Each set of sizing errors is drawn from its own named seed, so changing the size of one leaves the others as they were

function assess(m; seeds)
    hδ, hu = logit_raw(m), logit_std(m)
    sizing_errors(var, n) = randn(Xoshiro(seeds[var]), Float32, 2, n)
    ρ, δ_star = nearest_failure(hδ, zeros(Float32, 2, 1))
    mc = direct_mc(hu, sizing_errors(:monte_carlo, 1_000_000))
    evidence = search_evidence(hu, sizing_errors(:search_starts, STARTS))
    check = detection_check(hu, sizing_errors(:detection_check, 20_000), mc.p)
    margins = demand_margins(hδ, SIGMA .* sizing_errors(:margins, N_DEMANDS))
    return (; model = m, ρ = ρ[1], δ_star = vec(δ_star), mc, margins, evidence, check, hδ)
end

#= ***************************************************************************
Functions for presenting results
*************************************************************************** =#

# The mean and standard deviation of a model's margin over the sampled demands

margin_mean(r) = filter(isfinite, r.margins) |> mean
margin_sd(r)   = filter(isfinite, r.margins) |> std

# Working table for point 1: robustness margin, the margin over demands, and reliability

function summary_table(a, b)
    row(label, f, fmt) = (quantity = label, model_A = Printf.format(Printf.Format(fmt), f(a)), model_B = Printf.format(Printf.Format(fmt), f(b)))
    interval(x) = @sprintf("%.2e (%.2e to %.2e)", x.p, x.lo, x.hi)
    summary_df = DataFrame([
        row("Robustness margin: the margin at the reference input, rho_x (measurement units)", r -> r.ρ, "%.3f"),
        row("Nearest failure: sizing error in feature 1", r -> r.δ_star[1], "%.2f"),
        row("Nearest failure: sizing error in feature 2", r -> r.δ_star[2], "%.2f"),
        row("Margin over operational demands: mean (measurement units)", margin_mean, "%.3f"),
        row("Margin over operational demands: standard deviation (measurement units)", margin_sd, "%.3f"),
        row("Mean margin divided by its standard deviation", r -> margin_mean(r) / margin_sd(r), "%.2f"),
        (quantity = "Probability of failure: direct Monte Carlo, N = 1e6 (95% interval)", model_A = interval(a.mc), model_B = interval(b.mc)),
    ])
    return summary_df
end

#=
Working table for point 2. One row per model and reach: the measured and
predicted chance that one start reaches a failure, the result of the search,
and the probability of failure after it, read as random testing and translated
by the power of the search.
=#

function search_power_table(a, b)
    interval(x) = @sprintf("%.1e (%.1e to %.1e)", x.mid, x.lo, x.hi)
    power_df = DataFrame([(model = name,
                           reach_sd = @sprintf("%.1f", e.c),
                           chance_one_start_reaches_a_failure_measured = @sprintf("%.4f", x.measured),
                           chance_predicted = @sprintf("%.4f", x.predicted),
                           failures_reached = @sprintf("%d of %d", e.k, e.n),
                           p_fail_read_as_random_testing_median_and_90pct = interval(e.as_random),
                           p_fail_translated_median_and_90pct = interval(e.translated),
                           p_fail_monte_carlo = @sprintf("%.1e", r.mc.p))
                          for (name, r) ∈ (("A", a), ("B", b)) for (e, x) ∈ zip(r.evidence, r.check)])
    return power_df
end

#=
Table 5 of the paper, rebuilt from the results and formatted as it is printed
there, so that every number in it can be checked.
=#

# An integer as a superscript, for powers of ten

superscript(n) = join(Dict('-' => '⁻', '0' => '⁰', '1' => '¹', '2' => '²', '3' => '³', '4' => '⁴',
                           '5' => '⁵', '6' => '⁶', '7' => '⁷', '8' => '⁸', '9' => '⁹')[c] for c ∈ string(n))

# A number at its power of ten, to one decimal place: 3.1 × 10⁻⁴

function power_of_ten(x)
    e = floor(Int, log10(x))
    mantissa = round(x / 10.0^e; digits = 1)
    mantissa ≥ 10 && ((mantissa, e) = (mantissa / 10, e + 1))   # 9.96 rounds up to the next power
    return @sprintf("%.1f × 10%s", mantissa, superscript(e))
end

# Describe an architecture from the network itself: every layer but the last is hidden

function hidden_layers(m)
    hidden = m.layers[1:end-1]
    activation = replace(string(first(hidden).σ), "relu" => "ReLU")
    return "$(length(hidden)) × $(size(first(hidden).weight, 1)), $activation"
end

function paper_table(a, b)
    row(label, f) = (quantity = label, model_A = f(a), model_B = f(b))
    table_df = DataFrame([
        row("Hidden layers", r -> hidden_layers(r.model)),
        (quantity = "Training data", model_A = "as measured in operation",
         model_B = "additional error of standard deviation $(EXTRA_ERROR_B) in each feature"),
        row("Robustness at the reference case, ρₓ(x̄)", r -> @sprintf("%.2f", r.ρ)),
        row("ρₓ(x) over x ~ D: mean (standard deviation)", r -> @sprintf("%.2f (%.2f)", margin_mean(r), margin_sd(r))),
        row("p_fail, direct Monte Carlo, N_MC = 10$(superscript(round(Int, log10(a.mc.n))))", r -> power_of_ten(r.mc.p)),
    ])
    return table_df
end

#= ***************************************************************************
Training and assessing the two models
*************************************************************************** =#

model_a = train_model_a(); model_b = train_model_b()

a = assess(model_a; seeds = SEEDS_A); b = assess(model_b; seeds = SEEDS_B)

models = (("A", a), ("B", b))

#= ***************************************************************************
Point 1: a lower robustness margin can go with a higher reliability
*************************************************************************** =#

summary_df = summary_table(a, b)

CSV.write(joinpath(OUT, "summary.csv"), summary_df)

pretty_table(summary_df; column_labels = ["", "Model A", "Model B"], alignment = :l, fit_table_in_display_horizontally = false)
@printf("\nModel B has %.1f times the robustness margin of model A, and is %.0f times as likely to fail.\n\n", b.ρ / a.ρ, b.mc.p / a.mc.p)

#= ***************************************************************************
Point 2: the power of the search, as a likelihood, updates reliability
*************************************************************************** =#

power_df = search_power_table(a, b)

CSV.write(joinpath(OUT, "search_power.csv"), power_df)

pretty_table(power_df; alignment = :l, fit_table_in_display_horizontally = false,
             column_labels = ["model", "reach", "measured", "predicted", "reached", "read as random testing", "translated by its power", "Monte Carlo"],
             title = "Search power: the probability of failure after a search from $(STARTS) sampled demands")

#= ***************************************************************************
Table 5 of the paper
*************************************************************************** =#

table_5_df = paper_table(a, b); labels = ["", "Model A", "Model B"]

println()
pretty_table(table_5_df; column_labels = labels, alignment = :l, fit_table_in_display_horizontally = false,
             title = "Table 5. Robustness and reliability of two competing models")

open(joinpath(OUT, "table_5.md"), "w") do io
    pretty_table(io, table_5_df; column_labels = labels, alignment = :l, backend = :markdown)
end

#= ***************************************************************************
Plot data
*************************************************************************** =#

#=
One tidy data frame for each thing a figure draws, at full precision.
The figures of the paper are drawn from the files written from these and nothing else.
=#

# The reference case and the sizing error of each feature

system_df = DataFrame(feature = 1:2, critical_defect = MU, sizing_error_sd = SIGMA)

# One row per model: robustness, nearest failure, probability of failure, mean and spread of the margin

models_df = DataFrame([(model = name, rho_x = r.ρ, nearest_failure_1 = r.δ_star[1], nearest_failure_2 = r.δ_star[2],
                        p_fail = r.mc.p, p_fail_lo = r.mc.lo, p_fail_hi = r.mc.hi,
                        margin_mean = margin_mean(r), margin_sd = margin_sd(r))
                       for (name, r) ∈ models])

# The margin of every sampled demand, by model

margins_df = [DataFrame(model = name, margin = r.margins) for (name, r) ∈ models] |>
    dfs -> reduce(vcat, dfs)

# The logit of each model on a grid of sizing errors; the failure domain is where it is negative

d1 = -3.7:0.02:3.7; d2 = -1.5:0.02:0.8
grid = hcat(repeat(d1; outer = length(d2)), repeat(d2; inner = length(d1)))'

failure_grid_df = [DataFrame(model = name, sizing_error_1 = grid[1, :], sizing_error_2 = grid[2, :], logit = r.hδ(Float32.(grid)))
                   for (name, r) ∈ models] |>
    dfs -> reduce(vcat, dfs)

# The chance that one start reaches a failure, against the probability of failure, for each reach

p_values = 10 .^ range(-5, log10(0.3); length = 200)

detection_predicted_df = DataFrame([(reach = c, p_fail = x, chance = detection(x, c)) for c ∈ REACHES for x ∈ p_values])

# The same chance as measured on each model

detection_measured_df = DataFrame([(model = name, reach = x.c, p_fail = r.mc.p, chance_measured = x.measured, chance_predicted = x.predicted)
                                   for (name, r) ∈ models for x ∈ r.check])

# The probability of failure after the search: median and 90% credible interval,
# for each model, reach and reading of the result

posteriors_df = DataFrame([(model = name, reach = e.c, failures_reached = e.k, starts = e.n, reading = reading,
                            lo = q.lo, median = q.mid, hi = q.hi)
                           for (name, r) ∈ models for e ∈ r.evidence
                           for (reading, q) ∈ (("power accounted for", e.translated), ("read as random testing", e.as_random))])

# Write each data frame to its own file

for (name, df) ∈ (("system", system_df), ("models", models_df), ("margins", margins_df), ("failure_grid", failure_grid_df),
                  ("detection_predicted", detection_predicted_df), ("detection_measured", detection_measured_df),
                  ("posteriors", posteriors_df))
    CSV.write(joinpath(PLOT, "$name.csv"), df)
end

println("\nWrote $(OUT)/{summary,search_power}.csv, $(OUT)/table_5.md and $(PLOT)/*.csv.")

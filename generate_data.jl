"""
generate_data.jl — Synthetic enterovirus outbreak generator. NOT part of the agent workflow.

Multi-strain, age-structured, regional, seasonally-forced enterovirus model.
  • Two routes of transmission: respiratory (autumn-peaking) + fecal-oral (summer-peaking)
  • 6 age groups with U-shaped IFR (children 0-4 and elderly 75+ at highest risk)
  • 12 UK regions with spatial coupling via border/sea adjacency graph
  * Two strains: strain 2 emerges at ~day 270 (~9 months), 1.43x more transmissible,
    10% cross-protection from recovering from strain 1
  • Simulation starts in March (Day 0 = 1 March), seeded in London

Run once to produce data/dataset.csv and data/metadata.json before starting an
autoresearch experiment. The agent never reads or modifies this file.

Usage:
  julia --project generate_data.jl [--days D] [--seed S] [--data-dir DIR]
                                    [--coupling EPS] [--beta-scale2 SCALE]
                                    [--emerge-day DAY]

Output CSV columns: day, region, age_group, strain, new_cases, new_deaths
"""

using OrdinaryDiffEq
using CSV
using DataFrames
using JSON3
using Distributions
using ArgParse
using Random
using TOML

# ─────────────────────────────────────────────────────────────────────────────
#  Model dimensions
# ─────────────────────────────────────────────────────────────────────────────

const N_REGIONS = 12
const N_AGES    = 6
const N_COMP    = 11   # compartments per (region, age) block
const N_VARS    = N_REGIONS * N_AGES * N_COMP   # 792 state variables

# Compartment slot offsets within each (r, a) block (1-indexed)
const COMP_S    = 1   # Susceptible to both strains
const COMP_E1   = 2   # Exposed, strain 1
const COMP_I1   = 3   # Infectious, strain 1
const COMP_R1   = 4   # Recovered strain 1 (90% susceptible to strain 2)
const COMP_E2   = 5   # Exposed, strain 2  (from S or R1)
const COMP_I2   = 6   # Infectious, strain 2
const COMP_RALL = 7   # Recovered from strain 2 (or both strains)
const COMP_D1   = 8   # Cumulative deaths, strain 1
const COMP_D2   = 9   # Cumulative deaths, strain 2
const COMP_CE1  = 10  # Cumulative new exposures, strain 1  (for daily-new-case extraction)
const COMP_CE2  = 11  # Cumulative new exposures, strain 2

# ─────────────────────────────────────────────────────────────────────────────
#  UK region definitions
# ─────────────────────────────────────────────────────────────────────────────

const REGION_NAMES = [
    "Scotland", "North East", "North West", "Yorkshire and The Humber",
    "East Midlands", "West Midlands", "East of England", "London",
    "South East", "South West", "Wales", "Northern Ireland",
]

# Approximate region populations (thousands, 2021 Census)
const REGION_POP_K = [5_479, 2_652, 7_359, 5_482, 4_934, 5_902,
                      6_296, 8_982, 9_180, 5_661, 3_136, 1_893]

# ─────────────────────────────────────────────────────────────────────────────
#  Age group definitions
# ─────────────────────────────────────────────────────────────────────────────

const AGE_LABELS = ["0-4", "5-14", "15-44", "45-64", "65-74", "75+"]

# UK age-group population fractions (approximate)
const AGE_FRACS  = [0.060, 0.120, 0.385, 0.250, 0.100, 0.085]

# Infection-fatality ratios — U-shaped: children and elderly at higher risk
# Enterovirus: significant severity at extremes of age
const IFR_S1 = [0.00150, 0.00010, 0.00005, 0.00040, 0.00200, 0.00600]
const IFR_S2 = [0.00200, 0.00015, 0.00008, 0.00060, 0.00300, 0.00900]

# ─────────────────────────────────────────────────────────────────────────────
#  Age-structured contact matrix  (POLYMOD-style, per capita contacts per day)
#
#  Satisfies reciprocity: N_frac[i] * CMAT[i,j] ~= N_frac[j] * CMAT[j,i]
#  Constructed from upper-triangle values and the reciprocity condition.
#  Strong assortative mixing for school-age children and working adults.
#
#  Groups:   0-4    5-14   15-44  45-64  65-74   75+
# ─────────────────────────────────────────────────────────────────────────────
const CMAT = Float64[
    2.500  1.500  3.000  0.400  0.150  0.080;   # 0-4
    0.750  8.500  1.500  0.400  0.150  0.060;   # 5-14
    0.468  0.468  7.800  2.100  0.400  0.140;   # 15-44
    0.096  0.192  3.234  5.800  1.000  0.300;   # 45-64
    0.090  0.180  1.540  2.500  3.500  0.800;   # 65-74
    0.057  0.085  0.635  0.882  0.941  2.000;   # 75+
]

# ─────────────────────────────────────────────────────────────────────────────
#  Regional adjacency  (symmetric; 1.0 = land border, 0.3 = sea link)
#
#  Index: 1=Scotland  2=NE      3=NW       4=Yorkshire  5=E.Midlands  6=W.Midlands
#         7=East      8=London  9=SE      10=SW         11=Wales      12=NI
# ─────────────────────────────────────────────────────────────────────────────
function _build_adjacency()
    A = zeros(Float64, N_REGIONS, N_REGIONS)
    links = [
        (1,  2, 1.0), (1,  3, 1.0), (1, 12, 0.3),   # Scotland
        (2,  3, 1.0), (2,  4, 1.0),                   # North East
        (3,  4, 1.0), (3,  5, 1.0), (3,  6, 1.0),    # North West
        (3, 11, 1.0), (3, 12, 0.3),
        (4,  5, 1.0),                                  # Yorkshire
        (5,  6, 1.0), (5,  7, 1.0),                   # East Midlands
        (6,  7, 1.0), (6, 10, 1.0), (6, 11, 1.0),    # West Midlands
        (7,  8, 1.0), (7,  9, 1.0),                   # East of England
        (8,  9, 1.0),                                  # London
        (9, 10, 1.0),                                  # South East
        (10,11, 1.0),                                  # South West
    ]
    for (i, j, w) in links
        A[i, j] = w
        A[j, i] = w
    end
    return A
end
const ADJACENCY = _build_adjacency()

# ─────────────────────────────────────────────────────────────────────────────
#  Load parameters from params.toml
# ─────────────────────────────────────────────────────────────────────────────

const _P = TOML.parsefile(joinpath(@__DIR__, "params.toml"))

const _DEFAULTS = Dict(
    :days          => _P["simulation"]["days"],
    :seed          => _P["simulation"]["seed"],
    :data_dir      => _P["simulation"]["data_dir"],

    :beta_resp_0   => _P["transmission"]["beta_resp_0"],
    :delta_resp    => _P["transmission"]["delta_resp"],
    :phi_resp      => _P["transmission"]["phi_resp"],

    :beta_fo_0     => _P["transmission"]["beta_fo_0"],
    :delta_fo      => _P["transmission"]["delta_fo"],
    :phi_fo        => _P["transmission"]["phi_fo"],

    :omega         => _P["disease"]["omega"],
    :sigma         => _P["disease"]["sigma"],
    :gamma         => _P["disease"]["gamma"],
    :cross_protect => _P["disease"]["cross_protect"],

    :epsilon       => _P["spatial"]["epsilon"],

    :beta2_scale   => _P["strain2"]["beta_scale"],
    :t_emerge      => _P["strain2"]["emerge_day"],
    :seed_E2       => _P["strain2"]["seed_E2"],
)

# ─────────────────────────────────────────────────────────────────────────────
#  Helper: linear index into the state vector
#  vidx(r, a, c) where r in 1..N_REGIONS, a in 1..N_AGES, c in 1..N_COMP
# ─────────────────────────────────────────────────────────────────────────────
@inline vidx(r, a, c) = (r - 1)*N_AGES*N_COMP + (a - 1)*N_COMP + c

# ─────────────────────────────────────────────────────────────────────────────
#  Build N_pop matrix  [region x age]  (absolute population counts)
# ─────────────────────────────────────────────────────────────────────────────
function _make_npop()
    N_pop = zeros(Float64, N_REGIONS, N_AGES)
    for r in 1:N_REGIONS
        total = REGION_POP_K[r] * 1_000.0
        for a in 1:N_AGES
            N_pop[r, a] = total * AGE_FRACS[a]
        end
    end
    return N_pop
end

# ─────────────────────────────────────────────────────────────────────────────
#  ODE right-hand side  —  792 state variables
#
#  Compartment structure per (region r, age a):
#    S -> E1 -> I1 -> R1 --(reduced rate)--> E2 -> I2 -> Rall
#    S --(full rate)--------> E2 -> I2 -> Rall
#    I1 -> D1  (cumulative deaths, strain 1)
#    I2 -> D2  (cumulative deaths, strain 2)
#    CE1, CE2: monotone cumulative-exposure accumulators for new-case extraction
#
#  Seasonal forcing (day 0 = 1 March):
#    beta_resp(t) = beta_resp_0 * (1 + delta_resp * cos(2*pi*(t - phi_resp)/365))  [autumn peak]
#    beta_fo(t)   = beta_fo_0   * (1 + delta_fo   * cos(2*pi*(t - phi_fo  )/365))  [summer peak]
#    beta1(t) = beta_resp(t) + beta_fo(t)
#    beta2(t) = 1.43 * beta1(t)
#
#  Force of infection:
#    lambda_s[r,a] = beta_s * sum_{a'} CMAT[a,a'] * { I_s[r,a']/N[r,a']
#                   + eps * sum_{r'} A[r,r'] * I_s[r',a']/N[r',a'] }
# ─────────────────────────────────────────────────────────────────────────────
function _ode!(du, u, p, t)
    (beta_resp_0, beta_fo_0, delta_resp, delta_fo, phi_resp, phi_fo,
     sigma, gamma, mu1, mu2, cross_protect, omega,
     N_pop, C, A, eps, beta2_scale) = p

    # Seasonal transmission rates (both routes)
    beta_resp = beta_resp_0 * (1.0 + delta_resp * cos(2*pi * (t - phi_resp) / 365.0))
    beta_fo   = beta_fo_0   * (1.0 + delta_fo   * cos(2*pi * (t - phi_fo  ) / 365.0))
    beta1 = beta_resp + beta_fo
    beta2 = beta2_scale * beta1

    for r in 1:N_REGIONS
        for a in 1:N_AGES
            # ── Force of infection at (r, a) ──────────────────────────────
            # Inner loops are allocation-free; adjacency sparsity checked inline.
            lambda1 = 0.0
            lambda2 = 0.0
            for a2 in 1:N_AGES
                C_val = C[a, a2]
                # Same-region infectious individuals
                lambda1 += C_val * u[vidx(r, a2, COMP_I1)] / N_pop[r, a2]
                lambda2 += C_val * u[vidx(r, a2, COMP_I2)] / N_pop[r, a2]
                # Coupled neighbouring regions
                for r2 in 1:N_REGIONS
                    w = A[r, r2]
                    if w > 0.0
                        lambda1 += eps * w * C_val * u[vidx(r2, a2, COMP_I1)] / N_pop[r2, a2]
                        lambda2 += eps * w * C_val * u[vidx(r2, a2, COMP_I2)] / N_pop[r2, a2]
                    end
                end
            end
            lambda1 *= beta1
            lambda2 *= beta2

            b    = (r - 1)*N_AGES*N_COMP + (a - 1)*N_COMP
            S    = u[b + COMP_S   ]
            E1   = u[b + COMP_E1  ]
            I1   = u[b + COMP_I1  ]
            R1   = u[b + COMP_R1  ]
            E2   = u[b + COMP_E2  ]
            I2   = u[b + COMP_I2  ]
            Rall = u[b + COMP_RALL]
            mu1a = mu1[a]
            mu2a = mu2[a]

            # R1 -> E2 at reduced rate: 10% protection means 90% susceptible
            lambda2_R1 = (1.0 - cross_protect) * lambda2

            # Waning immunity: R1 -> S and Rall -> S at rate omega (SEIRS extension)
            du[b + COMP_S   ] = -lambda1*S - lambda2*S + omega*R1 + omega*Rall
            du[b + COMP_E1  ] =  lambda1*S - sigma*E1
            du[b + COMP_I1  ] =  sigma*E1 - (gamma + mu1a)*I1
            du[b + COMP_R1  ] =  gamma*I1 - lambda2_R1*R1 - omega*R1
            du[b + COMP_E2  ] =  lambda2*S + lambda2_R1*R1 - sigma*E2
            du[b + COMP_I2  ] =  sigma*E2 - (gamma + mu2a)*I2
            du[b + COMP_RALL] =  gamma*I2 - omega*Rall
            du[b + COMP_D1  ] =  mu1a*I1
            du[b + COMP_D2  ] =  mu2a*I2
            du[b + COMP_CE1 ] =  lambda1*S                       # cumulative new S1 exposures
            du[b + COMP_CE2 ] =  lambda2*S + lambda2_R1*R1      # cumulative new S2 exposures
        end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
#  generate()  —  solve ODE, add Poisson observation noise, return DataFrame
# ─────────────────────────────────────────────────────────────────────────────
function generate(;
    days          = _DEFAULTS[:days],
    seed          = _DEFAULTS[:seed],
    beta_resp_0   = _DEFAULTS[:beta_resp_0],
    beta_fo_0     = _DEFAULTS[:beta_fo_0],
    delta_resp    = _DEFAULTS[:delta_resp],
    delta_fo      = _DEFAULTS[:delta_fo],
    phi_resp      = _DEFAULTS[:phi_resp],
    phi_fo        = _DEFAULTS[:phi_fo],
    sigma         = _DEFAULTS[:sigma],
    gamma         = _DEFAULTS[:gamma],
    cross_protect = _DEFAULTS[:cross_protect],
    omega         = _DEFAULTS[:omega],
    epsilon       = _DEFAULTS[:epsilon],
    beta2_scale   = _DEFAULTS[:beta2_scale],
    t_emerge      = _DEFAULTS[:t_emerge],
    seed_E2       = _DEFAULTS[:seed_E2],
)
    rng   = MersenneTwister(seed)
    N_pop = _make_npop()

    # Per-age death rates back-calculated from IFR:  IFR = mu/(gamma+mu)  ->  mu = IFR*gamma/(1-IFR)
    mu1 = [IFR_S1[a] * gamma / (1.0 - IFR_S1[a]) for a in 1:N_AGES]
    mu2 = [IFR_S2[a] * gamma / (1.0 - IFR_S2[a]) for a in 1:N_AGES]

    # ── Initial conditions ───────────────────────────────────────────────────
    u0 = zeros(Float64, N_VARS)
    for r in 1:N_REGIONS, a in 1:N_AGES
        u0[vidx(r, a, COMP_S)] = N_pop[r, a]
    end
    # Seed strain 1 in London (r=8), working-age adults (a=3, 15-44) on day 0
    let r = 8, a = 3
        b  = (r - 1)*N_AGES*N_COMP + (a - 1)*N_COMP
        E0 = 10.0; I0 = 5.0
        u0[b + COMP_S ] -= E0 + I0
        u0[b + COMP_E1] += E0
        u0[b + COMP_I1] += I0
    end

    # ── ODE parameters ──────────────────────────────────────────────────────
    p = (beta_resp_0, beta_fo_0, delta_resp, delta_fo, phi_resp, phi_fo,
         sigma, gamma, mu1, mu2, cross_protect, omega,
         N_pop, CMAT, ADJACENCY, epsilon, beta2_scale)

    # ── Strain-2 emergence callback (DiscreteCallback at t = t_emerge) ──────
    condition_emerge(u, t, integrator) = t == t_emerge
    function affect_emerge!(integrator)
        r_em, a_em = 8, 3   # London, 15-44 working adults
        b_em       = (r_em - 1)*N_AGES*N_COMP + (a_em - 1)*N_COMP
        actual     = min(seed_E2, max(0.0, integrator.u[b_em + COMP_S]))
        integrator.u[b_em + COMP_E2] += actual
        integrator.u[b_em + COMP_S ] -= actual
    end
    cb = DiscreteCallback(condition_emerge, affect_emerge!, save_positions=(false, false))

    # ── Solve ────────────────────────────────────────────────────────────────
    prob = ODEProblem(_ode!, u0, (0.0, Float64(days)), p)
    sol  = solve(prob, Tsit5();
                 saveat   = 1.0,
                 reltol   = 1e-6,
                 abstol   = 1e-8,
                 callback = cb,
                 tstops   = [t_emerge])

    n_t    = length(sol.t)   # days+1 time points (t = 0,1,...,days)
    n_days = n_t - 1

    # ── Extract daily new cases & deaths, add Poisson noise ─────────────────
    total_rows = N_REGIONS * N_AGES * 2 * n_days
    day_col    = Vector{Int}(undef, total_rows)
    reg_col    = Vector{String}(undef, total_rows)
    age_col    = Vector{String}(undef, total_rows)
    strain_col = Vector{String}(undef, total_rows)
    cases_col  = Vector{Int}(undef, total_rows)
    deaths_col = Vector{Int}(undef, total_rows)

    row = 1
    for r in 1:N_REGIONS, a in 1:N_AGES, s in 1:2
        ce_vi = vidx(r, a, s == 1 ? COMP_CE1 : COMP_CE2)
        d_vi  = vidx(r, a, s == 1 ? COMP_D1  : COMP_D2 )
        for t in 1:n_days
            true_cases  = max(0.0, sol[ce_vi, t+1] - sol[ce_vi, t])
            true_deaths = max(0.0, sol[d_vi,  t+1] - sol[d_vi,  t])
            day_col[row]    = t
            reg_col[row]    = REGION_NAMES[r]
            age_col[row]    = AGE_LABELS[a]
            strain_col[row] = "strain_$(s)"
            cases_col[row]  = rand(rng, Poisson(max(1e-9, true_cases)))
            deaths_col[row] = rand(rng, Poisson(max(1e-9, true_deaths)))
            row += 1
        end
    end

    return DataFrame(
        day        = day_col,
        region     = reg_col,
        age_group  = age_col,
        strain     = strain_col,
        new_cases  = cases_col,
        new_deaths = deaths_col,
    )
end

# ─────────────────────────────────────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
function main()
    s = ArgParseSettings(description = "Generate synthetic enterovirus outbreak dataset")
    @add_arg_table! s begin
        "--days";       help="Simulation length (days)";        arg_type=Int;     default=_DEFAULTS[:days]
        "--seed";       help="RNG seed";                        arg_type=Int;     default=_DEFAULTS[:seed]
        "--coupling";   help="Inter-region coupling (eps)";     arg_type=Float64; default=_DEFAULTS[:epsilon]
        "--beta-scale2"; help="Strain-2 transmissibility scale"; arg_type=Float64; default=_DEFAULTS[:beta2_scale]
        "--emerge-day"; help="Day strain 2 seed is introduced"; arg_type=Float64; default=_DEFAULTS[:t_emerge]
        "--omega";      help="Immunity waning rate (1/days)";   arg_type=Float64; default=_DEFAULTS[:omega]
        "--data-dir";   help="Output directory";                arg_type=String;  default=_DEFAULTS[:data_dir]
    end
    args = parse_args(s)

    days      = args["days"]
    seed      = args["seed"]
    epsilon   = args["coupling"]
    beta2sc   = args["beta-scale2"]
    t_emerge  = args["emerge-day"]
    omega     = args["omega"]
    dir       = args["data-dir"]

    println("[generate] Enterovirus outbreak: days=$(days), seed=$(seed)")
    println("[generate]   regions=$(N_REGIONS), age_groups=$(N_AGES), strains=2")
    println("[generate]   strain 2 emerges day $(Int(t_emerge)), beta2=$(beta2sc)*beta1, coupling eps=$(epsilon)")

    df = generate(days        = days,
                  seed        = seed,
                  epsilon     = epsilon,
                  beta2_scale = beta2sc,
                  t_emerge    = t_emerge,
                  omega       = omega)

    # ── Metadata ─────────────────────────────────────────────────────────────
    adj_list = Dict{String,Vector{String}}()
    for r in 1:N_REGIONS
        adj_list[REGION_NAMES[r]] = [REGION_NAMES[r2]
                                     for r2 in 1:N_REGIONS if ADJACENCY[r, r2] > 0]
    end

    meta = Dict(
        "source_file"           => "simulated",
        "model"                 => "SEIRS2-age-regional-seasonal-enterovirus",
        "n_rows"                => nrow(df),
        "time_unit"             => "days",
        "simulation_days"       => days,
        "simulation_start"      => "1 March (Day 0 = March 1)",
        "outbreak_seed"         => "London (strain 1, day 0, working adults 15-44)",
        "columns"               => ["day","region","age_group","strain","new_cases","new_deaths"],
        "regions"               => REGION_NAMES,
        "region_populations_k"  => REGION_POP_K,
        "age_groups"            => AGE_LABELS,
        "age_fractions"         => AGE_FRACS,
        "ifr_strain1"           => Dict(AGE_LABELS[a] => IFR_S1[a] for a in 1:N_AGES),
        "ifr_strain2"           => Dict(AGE_LABELS[a] => IFR_S2[a] for a in 1:N_AGES),
        "strains"               => ["strain_1", "strain_2"],
        "strain2_emerge_day"    => Int(t_emerge),
        "strain2_beta_scale"    => beta2sc,
        "strain2_cross_protection" => "10% (R1 have 90% residual susceptibility to strain 2)",
        "adjacency_land_sea"    => adj_list,
        "adjacency_weights"     => "1.0 = land border; 0.3 = sea link (NI-Scotland, NI-NW)",
        "transmission_routes"   => [
            "respiratory  -- beta_resp(t) = beta_resp_0 * (1 + 0.40*cos(2*pi*(t-185)/365)), peak ~September",
            "fecal-oral   -- beta_fo(t)   = beta_fo_0   * (1 + 0.50*cos(2*pi*(t-92)/365)),  peak ~June",
        ],
        "parameters"            => Dict(
            "sigma"             => _DEFAULTS[:sigma],
            "gamma"             => _DEFAULTS[:gamma],
            "beta_resp_0"       => _DEFAULTS[:beta_resp_0],
            "beta_fo_0"         => _DEFAULTS[:beta_fo_0],
            "delta_resp"        => _DEFAULTS[:delta_resp],
            "delta_fo"          => _DEFAULTS[:delta_fo],
            "phi_resp_days_from_march" => _DEFAULTS[:phi_resp],
            "phi_fo_days_from_march"   => _DEFAULTS[:phi_fo],
            "epsilon_coupling"  => epsilon,
            "beta2_scale"       => beta2sc,
            "cross_protect"     => _DEFAULTS[:cross_protect],
            "omega"             => omega,
        ),
        "simulation"            => true,
    )

    # ── Observed dataset: strain labels removed, counts aggregated ───────────
    # Simulates the perspective of a surveillance system that does not
    # distinguish between strains — only day, region, and age_group are known.
    df_obs = combine(
        groupby(df, [:day, :region, :age_group]),
        :new_cases  => sum => :new_cases,
        :new_deaths => sum => :new_deaths,
    )
    sort!(df_obs, [:day, :region, :age_group])

    mkpath(dir)
    CSV.write(joinpath(dir, "dataset.csv"), df)
    CSV.write(joinpath(dir, "dataset_observed.csv"), df_obs)
    open(joinpath(dir, "metadata.json"), "w") do f
        JSON3.write(f, meta)
    end
    println("[generate] Wrote $(joinpath(dir, "dataset.csv")) ($(nrow(df)) rows, strain-labelled ground truth)")
    println("[generate] Wrote $(joinpath(dir, "dataset_observed.csv")) ($(nrow(df_obs)) rows, strain-blind observed)")
    println("[generate] Wrote $(joinpath(dir, "metadata.json"))")
end

main()

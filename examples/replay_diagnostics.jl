# SPDX-License-Identifier: MIT OR Apache-2.0

using SpikeStream

_replay_integer(x) = x isa Integer && !(x isa Bool)

function _replay_float_tolerance_ns(tolerance::AbstractFloat, duration_ns::Integer)
    iszero(tolerance) && return 0
    exponent_parts = split(string(tolerance), 'e')
    decimal_parts = split(first(exponent_parts), '.')
    exponent = length(exponent_parts) == 2 ? parse(Int, last(exponent_parts)) : 0
    fractional_digits = length(decimal_parts) == 2 ? length(last(decimal_parts)) : 0
    digits = join(decimal_parts)
    power = exponent - fractional_digits + 9
    power <= -length(digits) && return 0
    power >= 16 && return Int64(duration_ns)
    significand = parse(BigInt, digits)
    ticks = power >= 0 ? significand * big(10)^power : significand ÷ big(10)^(-power)
    return Int64(min(ticks, duration_ns))
end

"""
    replay_diagnostics(episode; count_only=false, tolerance=0.005)

Analyze a decoded, version-1 example episode. Times are integer nanoseconds
relative to the episode start. The observation window includes both endpoints.
Observed units without events are silent. Expected units outside the observed
set are missing. Weighted events require an explicit count-only projection.
"""
function replay_diagnostics(episode; count_only::Bool = false, tolerance::Real = 0.005)
    _replay_integer(episode.version) && episode.version == 1 ||
        throw(ArgumentError("unsupported example episode version"))
    duration_ns = episode.duration_ns
    _replay_integer(duration_ns) && 0 < duration_ns <= 2^52 ||
        throw(ArgumentError("duration must be in 1:2^52 nanoseconds"))

    all(_replay_integer, episode.unit_ids) ||
        throw(ArgumentError("unit ids must be integers"))
    all(_replay_integer, episode.observed_unit_ids) ||
        throw(ArgumentError("observed unit ids must be integers"))
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("tolerance must be finite and nonnegative"))

    ns_per_second = 1_000_000_000
    # Julia prints floats as round-trippable decimals. Scale that spelling exactly.
    tolerance_ns = if tolerance isa BigFloat
        if tolerance < 2.0^-32
            0
        elseif tolerance >= 2.0^23
            Int64(duration_ns)
        else
            floor(Int64, min(Rational{BigInt}(tolerance) * ns_per_second, duration_ns))
        end
    elseif tolerance isa AbstractFloat
        _replay_float_tolerance_ns(tolerance, duration_ns)
    elseif tolerance isa AbstractIrrational
        setprecision(BigFloat, 256) do
            floor(Int64, min(BigFloat(tolerance) * ns_per_second, duration_ns))
        end
    else
        floor(Int64, min(big(tolerance) * ns_per_second, duration_ns))
    end
    expected = Set(episode.unit_ids)
    observed = Set(episode.observed_unit_ids)
    issubset(observed, expected) || throw(ArgumentError("unknown observed unit"))
    times = Dict(id => Int64[] for id in observed)
    for event in episode.events
        _replay_integer(event.unit_id) ||
            throw(ArgumentError("event unit id must be an integer"))
        haskey(times, event.unit_id) || throw(ArgumentError("event for unobserved unit"))
        _replay_integer(event.t_ns) && 0 <= event.t_ns <= duration_ns ||
            throw(ArgumentError("event time outside episode"))
        if hasproperty(event, :weight) && !isnothing(event.weight)
            count_only || throw(ArgumentError("weighted events require count_only=true"))
            event.weight isa Real && isfinite(event.weight) ||
                throw(ArgumentError("event weight must be a finite real number"))
        end
        push!(times[event.unit_id], event.t_ns)
    end

    trains = SpikeTrain[SpikeTrain(id, times[id]) for id in sort!(collect(observed))]
    units = Dict(
        neuron_id(train) => begin
            # spike_features uses Float64, which represents these ticks and gaps exactly.
            features = spike_features(
                spike_times(train);
                t_start = 0,
                t_end = duration_ns,
                max_isi = 20_000_000,
            )
            SpikeFeatureSnapshot(
                features.count,
                features.density * ns_per_second,
                features.isi_mean / ns_per_second,
                features.isi_cv,
                features.burst_count,
            )
        end for train in trains
    )
    # The population summary needs a duration in seconds and has no gap thresholds.
    seconds = SpikeTrain[
        SpikeTrain(neuron_id(train), spike_times(train) .// ns_per_second; sorted = true) for train in trains
    ]
    return (
        units = units,
        missing_units = sort!(collect(setdiff(expected, observed))),
        population = population_spike_features(
            seconds;
            t_start = 0,
            t_end = Int64(duration_ns) // ns_per_second,
        ),
        synchrony = population_synchrony(trains; tolerance = tolerance_ns),
    )
end

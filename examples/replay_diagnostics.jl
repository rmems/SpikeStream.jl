# SPDX-License-Identifier: MIT OR Apache-2.0

using SpikeStream

"""
    replay_diagnostics(episode; count_only=false, tolerance=0.005)

Analyze a decoded, version-1 example episode. Times are integer nanoseconds
relative to the episode start. The observation window includes both endpoints.
Observed units without events are silent. Expected units outside the observed
set are missing. Weighted events require an explicit count-only projection.
"""
function replay_diagnostics(episode; count_only::Bool = false, tolerance::Real = 0.005)
    episode.version == 1 || throw(ArgumentError("unsupported example episode version"))
    duration_ns = episode.duration_ns
    duration_ns isa Integer && 0 < duration_ns <= 2^52 ||
        throw(ArgumentError("duration must be in 1:2^52 nanoseconds"))

    all(id -> id isa Integer, episode.unit_ids) ||
        throw(ArgumentError("unit ids must be integers"))
    all(id -> id isa Integer, episode.observed_unit_ids) ||
        throw(ArgumentError("observed unit ids must be integers"))
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("tolerance must be finite and nonnegative"))

    ns_per_second = 1_000_000_000
    tolerance_seconds = big(tolerance)
    if tolerance isa AbstractFloat
        # Recover simple decimal boundaries within half a floating-point step.
        tolerance_seconds =
            rationalize(BigInt, tolerance_seconds; tol = BigFloat(eps(tolerance)) / 2)
    end
    tolerance_ns = floor(Int64, min(tolerance_seconds * ns_per_second, duration_ns))
    expected = Set(episode.unit_ids)
    observed = Set(episode.observed_unit_ids)
    issubset(observed, expected) || throw(ArgumentError("unknown observed unit"))
    times = Dict(id => Int64[] for id in observed)
    for event in episode.events
        event.unit_id isa Integer ||
            throw(ArgumentError("event unit id must be an integer"))
        haskey(times, event.unit_id) || throw(ArgumentError("event for unobserved unit"))
        event.t_ns isa Integer && 0 <= event.t_ns <= duration_ns ||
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

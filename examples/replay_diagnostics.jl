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

    expected = Set(episode.unit_ids)
    observed = Set(episode.observed_unit_ids)
    issubset(observed, expected) || throw(ArgumentError("unknown observed unit"))
    all(id -> id isa Integer, expected) || throw(ArgumentError("unit ids must be integers"))
    times = Dict(id => Float64[] for id in observed)
    for event in episode.events
        haskey(times, event.unit_id) || throw(ArgumentError("event for unobserved unit"))
        event.t_ns isa Integer && 0 <= event.t_ns <= duration_ns ||
            throw(ArgumentError("event time outside episode"))
        if hasproperty(event, :weight) && !isnothing(event.weight)
            count_only || throw(ArgumentError("weighted events require count_only=true"))
            isfinite(event.weight) || throw(ArgumentError("event weight must be finite"))
        end
        push!(times[event.unit_id], event.t_ns / 1_000_000_000)
    end

    duration = duration_ns / 1_000_000_000
    trains = SpikeTrain[SpikeTrain(id, times[id]) for id in sort!(collect(observed))]
    units = Dict(
        neuron_id(train) =>
            spike_features(spike_times(train); t_start = 0.0, t_end = duration) for
        train in trains
    )
    return (
        units = units,
        missing_units = sort!(collect(setdiff(expected, observed))),
        population = population_spike_features(trains; t_start = 0.0, t_end = duration),
        synchrony = population_synchrony(trains; tolerance = tolerance),
    )
end

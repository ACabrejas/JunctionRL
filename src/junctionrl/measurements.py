"""Optional decision-window measurements for the three SUMO environments."""

from math import fsum
from statistics import pvariance

import gymnasium as gym

from .reward_catalog import REWARD_CATALOG, RewardMeasurements, score_reward
from .online_rewards import _DOWNSTREAM, _PED, validate_online_reward as validate_online_reward


# Only these fields can be obtained without enumerating incoming vehicles.
# A new or unknown dependency keeps the full sampler.
_LANE_FIELDS = frozenset("""
duration_seconds queues previous_queues queue_seconds queue_squared_seconds
queue_total_squared_seconds empty_seconds switches clearance_seconds demand
""".split()) | _PED | _DOWNSTREAM

_VEHICLE_FIELDS = frozenset("""
vehicle_count speed_sum normalized_speed_sum momentum_kg_m_s
max_wait_seconds wait_variance_seconds_squared
wait_seconds previous_wait_seconds stops stopped_age_sum_s
time_loss_seconds previous_time_loss_seconds
entry_time_loss_seconds previous_entry_time_loss_seconds
throughput
""".split())


def _wait_variance(waits):
    """SUMO reports whole seconds as floats. Round only the final quotient."""
    n = len(waits)
    if not n:
        return 0
    total = squares = 0
    for wait in waits:
        if type(wait) is not float or not wait.is_integer():
            return pvariance(waits)
        seconds = int(wait)
        total += seconds
        squares += seconds * seconds
    return (n * squares - total * total) / (n * n)


class MeasuredEnv(gym.Wrapper):
    """Retain physical measurements in info, separate from the policy input.

    Pass a catalogue reward to replace the environment reward. Without a name
    the original value, including its sampling convention, is returned unchanged.
    """

    def __init__(self, env, reward=None, *, parameters=None, combination=None, diagnostic=False, signals_only=False):
        super().__init__(env)
        self.reward = reward
        self.parameters = parameters or {}
        self.combination = combination
        self.diagnostic = diagnostic
        self.signals_only = signals_only and not reward and combination is None
        self._configure_vehicle_sampling(_VEHICLE_FIELDS)
        self.previous_wait = 0
        self.previous_time_loss = 0
        fields = REWARD_CATALOG[reward].required_fields if reward else frozenset()
        if combination is not None:
            from .experiments.reward_combination import measurement_fields

            if reward is not None:
                raise ValueError("Choose a single reward or a weighted combination.")
            fields = measurement_fields(combination)
        self.downstream = diagnostic or bool(fields & _DOWNSTREAM)
        self._required_fields = fields

    def _configure_vehicle_sampling(self, fields):
        self._sample_vehicles = bool(fields)
        self._need_speed_sum = "speed_sum" in fields
        self._need_normalized = "normalized_speed_sum" in fields
        self._need_momentum = "momentum_kg_m_s" in fields
        self._need_count = ("vehicle_count" in fields
                            or self._need_speed_sum or self._need_normalized or self._need_momentum)
        self._need_max_wait = "max_wait_seconds" in fields
        self._need_wait_var = "wait_variance_seconds_squared" in fields
        self._need_waits = self._need_max_wait or self._need_wait_var
        self._need_wait = "wait_seconds" in fields
        self._need_prev_wait = "previous_wait_seconds" in fields
        self._need_wait_tick = self._need_wait or self._need_prev_wait
        self._need_stops = "stops" in fields
        self._need_stop_age = "stopped_age_sum_s" in fields
        self._need_stopped = self._need_wait_tick or self._need_stops or self._need_stop_age
        self._need_time_loss = "time_loss_seconds" in fields
        self._need_prev_time_loss = "previous_time_loss_seconds" in fields
        self._need_loss_tick = self._need_time_loss or self._need_prev_time_loss
        self._need_entry_loss = "entry_time_loss_seconds" in fields
        self._need_prev_entry_loss = "previous_entry_time_loss_seconds" in fields
        self._need_entry_tick = self._need_entry_loss or self._need_prev_entry_loss
        self._need_throughput = "throughput" in fields
        self._need_edges = self._need_entry_tick or self._need_throughput
        self._need_speed_tick = self._need_stopped or self._need_loss_tick or self._need_entry_tick
        self._need_allowed_tick = self._need_loss_tick or self._need_entry_tick
        self._need_every_tick = self._need_speed_tick or self._need_throughput
        self._need_speed_endpoint = self._need_speed_sum or self._need_normalized or self._need_momentum
        self._need_allowed_endpoint = self._need_normalized

    def _use_reward_fields(self):
        """Called before reset only for unrecorded experiment episodes."""
        if self._required_fields and self._required_fields <= _LANE_FIELDS | _VEHICLE_FIELDS:
            self._configure_vehicle_sampling(self._required_fields & _VEHICLE_FIELDS)

    def reset(self, **kwargs):
        state, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        self.sim = sim = getattr(base, "_simulation", base)
        if hasattr(sim, "_lanes_by_approach"):
            self.groups = sim._lanes_by_approach
        elif hasattr(sim, "_network"):
            self.groups = tuple((lane,) if lane else () for row in sim._network.incoming for lane in row)
        else:
            self.groups = tuple((lane,) for lane in sim.network.lanes)
        self.lanes = tuple(lane for group in self.groups for lane in group)
        conn = getattr(sim, "_connection", None) or sim._conn
        from .junction_env import JunctionEnv

        if getattr(sim, "imported", None) is not None:
            self.signals = (sim.network.tls,)
            self._import_rate = (fsum(row["vehicles_per_hour"] for row in sim.demand["approaches"])
                                 if sim.demand["mode"] == "generated" else None)
        else:
            self.signals = tuple(sorted(conn.trafficlight.getIDList()))
        self.masses = {}

        self._subscriptions = None
        if (self._sample_vehicles and not self.signals_only
                and type(conn).__module__ == "traci.connection"
                and (self._need_speed_tick or self._need_allowed_tick)):
            from ._vehicle_sampling import VehicleSubscriptions

            self._subscriptions = VehicleSubscriptions(conn.lane, self.lanes)
        self._fixed_hold = type(sim) is JunctionEnv
        self.stop_age = {}
        self.last_indications = self._indications(conn)
        if self.downstream:
            self.connections = []
            for tls in self.signals:
                pairs = [(link[0], link[1]) for group in conn.trafficlight.getControlledLinks(tls)
                         for link in group if link[0] in self.lanes and link[1]]
                self.connections.append((sorted({a for a, b in pairs}), sorted({b for a, b in pairs})))
            self.outgoing = sorted({lane for _, lanes in self.connections for lane in lanes})
            self.capacity = {lane: max(1, int(conn.lane.getLength(lane) / 7.5)) for lane in self.outgoing}
        self.previous = RewardMeasurements(duration_seconds=1, queues=(0,) * len(self.groups),
                                           wait_seconds=0, time_loss_seconds=0)
        self.previous_wait = 0
        self.previous_time_loss = 0
        self.entry_losses = {}
        self.prior = {}
        self.crossed = 0
        self.stopped = set()
        self.incoming = set()
        self.edges = {}
        self.edge_for = {lane: conn.lane.getEdgeID(lane) for lane in self.lanes} if self._need_edges else {}
        self.pending = set()
        self.speed = self.normalized = self.momentum = 0.0
        self.waits = []
        self.previous_ped = (0,)
        self.previous_ped_wait = 0
        if getattr(sim, "_pedestrian_service", None):
            sim._pedestrian_service.measure_wait = not self.signals_only
        sim.on_second = self._sample
        return state, dict(info, signal_ids=self.signals, sensor_lanes=self.groups)

    def _indications(self, conn):
        return tuple(conn.trafficlight.getRedYellowGreenState(tls) for tls in self.signals)

    def _sample(self, conn, queues):
        self.ticks += 1
        self.queues = queues
        total = sum(queues)
        self.queue += total
        self.square += sum(q*q for q in queues)
        self.total_square += total*total
        self.empty += queues.count(0)
        signals = self._indications(conn)
        self.switches += sum("y" in now and "y" not in before
                             for before, now in zip(self.last_indications, signals, strict=True))
        self.clearance += sum("y" in signal or not ("G" in signal or "g" in signal)
                              for signal in signals)
        if not self.intervals or self.last_indications != signals:
            self.intervals.append([1, signals])
        else:
            self.intervals[-1][0] += 1
        self.last_indications = signals
        if self.signals_only:
            return
        if self.diagnostic:
            self.trace.append(queues)

        if self.downstream:
            # SUMO lane occupancy is net occupied length / lane length.
            self.occupancy = tuple(min(1.0, conn.lane.getLastStepOccupancy(lane))
                                   for lane in self.outgoing)
            halted = {lane: conn.lane.getLastStepHaltingNumber(lane) for lane in self.outgoing}
            self.spillback += sum(halted[lane] >= self.capacity[lane]
                                  for lane in self.outgoing)
            self.pressure = sum(abs(sum(conn.lane.getLastStepHaltingNumber(lane) for lane in incoming)
                                    - sum(halted[lane] for lane in outgoing))
                                for incoming, outgoing in self.connections)
        service = getattr(self.sim, "_pedestrian_service", None)
        if service:
            self.ped_queue = (service.waiting_persons,)
            self.ped_wait += service.waiting_persons
            self.ped_max = max(self.ped_max, service.max_wait_s)
            self.ped_out = service.completed_crossings - self.crossed

        if not self._sample_vehicles:
            return
        # JunctionEnv advances min(decision_s, remaining) ticks. The last tick
        # precedes terminal close. Variable-length holds keep sampling every tick.
        endpoint = (not self._fixed_hold or self.ticks == self.sim.decision_s
                    or self.sim.time == self.sim.duration)
        if not endpoint and not self._need_every_tick:
            return
        read_speed = self._need_speed_tick or (endpoint and self._need_speed_endpoint)
        read_allowed = self._need_allowed_tick or (endpoint and self._need_allowed_endpoint)
        read_wait = endpoint and self._need_waits
        read_mass = endpoint and self._need_momentum
        need_edges = self._need_edges
        need_stopped = self._need_stopped
        need_loss = self._need_loss_tick
        need_entry = self._need_entry_tick
        need_prev_entry = self._need_prev_entry_loss
        need_throughput = self._need_throughput
        subscriptions = self._subscriptions
        need_incoming = (self._need_stops or need_entry or need_throughput
                         or (self._need_momentum and self._need_every_tick)
                         or subscriptions is not None)
        need_present = need_incoming or (endpoint and self._need_count)
        if subscriptions:
            subscriptions.begin_tick(conn)
        if endpoint:
            self.speed = self.normalized = self.momentum = 0.0
            self.waits = []
        present = set() if need_present else None
        stopped = set() if need_stopped else None
        edges = {} if need_edges else None
        domain = conn.vehicle
        get_speed = domain.getSpeed if read_speed else None
        get_allowed = domain.getAllowedSpeed if read_allowed else None
        get_wait = domain.getWaitingTime if read_wait else None
        lane_domain = conn.lane
        get_ids = lane_domain.getLastStepVehicleIDs
        for lane in self.lanes:
            ids = subscriptions.ids(lane_domain, lane) if subscriptions else get_ids(lane)
            if not ids:
                continue
            if need_edges:
                edge = self.edge_for[lane]
            for vehicle in ids:
                if need_present:
                    present.add(vehicle)
                if need_edges:
                    edges[vehicle] = edge
                    if self.edges.get(vehicle, edge) != edge:
                        # A short connector can be traversed within one SUMO tick.
                        if need_throughput:
                            self.throughput += 1
                        if need_entry:
                            self.entry_losses.pop(vehicle, None)
                            if need_prev_entry:
                                self.prior.pop(vehicle, None)
                if subscriptions and (read_speed or read_allowed or read_wait):
                    speed, allowed, wait = subscriptions.read(domain, vehicle)
                    if read_wait:
                        self.waits.append(wait)
                else:
                    if read_speed:
                        speed = get_speed(vehicle)
                    if read_allowed:
                        allowed = get_allowed(vehicle)
                    if read_wait:
                        self.waits.append(get_wait(vehicle))
                if need_stopped:
                    if speed < 0.1:
                        stopped.add(vehicle)
                    else:
                        stopped.discard(vehicle)
                if endpoint and self._need_speed_sum:
                    self.speed += speed
                if read_mass:
                    mass = self.masses.get(vehicle)
                    if mass is None:
                        mass = self.masses[vehicle] = domain.getMass(vehicle)
                    self.momentum += speed * mass
                if read_allowed:
                    ratio = speed / allowed if allowed > 0 else 0.0
                    if endpoint and self._need_normalized:
                        self.normalized += ratio
                    if need_loss or need_entry:
                        loss = max(0.0, 1 - ratio)
                        if need_loss:
                            self.loss += loss
                        if need_entry:
                            self.entry_losses[vehicle] = self.entry_losses.get(vehicle, 0.0) + loss
        if need_stopped:
            if self._need_stops:
                self.stops += len((stopped - self.stopped) & self.incoming)
                self.stopped = stopped
            if self._need_stop_age:
                self.stop_age = {v: self.stop_age.get(v, 0) + 1 for v in stopped}
            if self._need_wait_tick:
                self.wait += len(stopped)
        if need_incoming:
            departed = self.incoming - present
            if departed:
                if subscriptions:
                    for vehicle in departed:
                        subscriptions.leave(domain, vehicle)
                if self._need_momentum:
                    for vehicle in departed:
                        self.masses.pop(vehicle, None)
                if need_entry:
                    for vehicle in departed:
                        self.entry_losses.pop(vehicle, None)
                        if need_prev_entry:
                            self.prior.pop(vehicle, None)
                if need_throughput:
                    self.pending.update(departed)
            self.incoming = present
        else:
            if endpoint and self._need_count:
                self.incoming = present
            if read_mass and self.masses:
                self.masses = {v: self.masses[v] for v in present}
        if need_edges:
            self.edges = edges
        # Count a crossing when the vehicle leaves the internal junction links.
        if need_throughput and self.pending:
            arrived = set(conn.simulation.getArrivedIDList())
            self.pending.difference_update(conn.simulation.getStartingTeleportIDList(),
                                           conn.simulation.getEndingTeleportIDList())
            cleared = {v for v in self.pending if v in arrived or not domain.getRoadID(v).startswith(":")}
            self.pending -= cleared
            self.throughput += len(cleared)

    def step(self, action):
        self.queue = self.square = self.total_square = self.empty = self.ticks = 0
        self.stops = self.wait = self.switches = self.clearance = self.throughput = 0
        if self._need_prev_entry_loss:
            self.prior = self.entry_losses.copy()
        self.ped_wait = self.ped_max = self.ped_out = 0
        self.ped_queue = None
        self.spillback = 0
        self.loss = 0.0
        self.intervals, self.trace = [], []
        state, reward, terminated, truncated, info = self.env.step(action)
        if self.ticks != info["step_duration_s"]:
            raise RuntimeError("Signal and measurement clocks disagree")
        if self.signals_only:
            return state, reward, terminated, truncated, dict(info, signal_intervals=self.intervals)
        ped = {}
        if self.ped_queue is not None:
            self.crossed += self.ped_out
            ped = dict(pedestrian_queues=self.ped_queue, previous_pedestrian_queues=self.previous_ped,
                       pedestrian_wait_seconds=self.ped_wait, pedestrian_delay_seconds=self.ped_wait,
                       previous_pedestrian_wait_seconds=self.previous_ped_wait,
                       pedestrian_max_wait_seconds=self.ped_max, pedestrian_throughput=self.ped_out)
            self.previous_ped, self.previous_ped_wait = self.ped_queue, self.ped_wait
        # Exogenous hourly demand on configured arms, fixed within each demand bin.
        if getattr(self.sim, "imported", None) is not None:
            demand = self._import_rate
        else:
            rates = self.sim.demand.hourly_rates_by_approach
            index = (info["sim_time_s"] - 1) * len(rates["N"]) // self.sim.duration
            demand = sum(values[index] for arm, values in rates.items()
                         if self.sim.scenario not in ("tee", "urban_t") or arm != "N")
            demand += (len(self.signals) - 1) * (rates['E'][index] + rates['W'][index])
            if self.sim.scenario == "five_leg":
                demand += 0.225 * (rates["E"][index] + rates["W"][index])
        extra = {}
        if self.downstream:
            extra = dict(network_pressure=self.pressure, downstream_occupancy=self.occupancy,
                         spillback_seconds=self.spillback)
        if self._sample_vehicles:
            if self._need_entry_loss:
                extra["entry_time_loss_seconds"] = fsum(self.entry_losses.values())
            if self._need_prev_entry_loss:
                extra["previous_entry_time_loss_seconds"] = fsum(self.prior.values())
            if self._need_wait:
                extra["wait_seconds"] = self.wait
            if self._need_prev_wait:
                extra["previous_wait_seconds"] = (self.previous.wait_seconds if self._need_wait
                                                  else self.previous_wait)
            if self._need_wait_tick:
                self.previous_wait = self.wait
            if self._need_time_loss:
                extra["time_loss_seconds"] = self.loss
            if self._need_prev_time_loss:
                extra["previous_time_loss_seconds"] = (self.previous.time_loss_seconds if self._need_time_loss
                                                       else self.previous_time_loss)
            if self._need_loss_tick:
                self.previous_time_loss = self.loss
            if self._need_momentum:
                extra["momentum_kg_m_s"] = self.momentum
            if self._need_stop_age:
                extra["stopped_age_sum_s"] = sum(self.stop_age.values())
            if self._need_count:
                extra["vehicle_count"] = len(self.incoming)
            if self._need_speed_sum:
                extra["speed_sum"] = self.speed
            if self._need_normalized:
                extra["normalized_speed_sum"] = self.normalized
            if self._need_max_wait:
                extra["max_wait_seconds"] = max(self.waits, default=0)
            if self._need_wait_var:
                extra["wait_variance_seconds_squared"] = _wait_variance(self.waits)
            if self._need_throughput:
                extra["throughput"] = self.throughput
            if self._need_stops:
                extra["stops"] = self.stops
        m = RewardMeasurements(**ped, **extra, demand=demand,
            duration_seconds=self.ticks, queues=self.queues, previous_queues=self.previous.queues,
            queue_seconds=self.queue, queue_squared_seconds=self.square,
            queue_total_squared_seconds=self.total_square, empty_seconds=self.empty,
            switches=self.switches, clearance_seconds=self.clearance,
        )
        self.previous = m
        info = dict(info, measurements=m.to_dict(), signal_intervals=self.intervals)
        if self.diagnostic:
            info["queue_trace"] = self.trace
        if self.reward:
            reward = score_reward(self.reward, m, **self.parameters)
        elif self.combination is not None:
            from .experiments.reward_combination import score_combination

            reward = score_combination(self.combination, m)
        return state, reward, terminated, truncated, info

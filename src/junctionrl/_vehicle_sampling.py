"""Connection-local subscriptions for the incoming lanes of one TraCI episode."""

from traci import constants as tc


class VehicleSubscriptions:
    def __init__(self, domain, lanes):
        self.owned = set()
        # Keep the queue observations used by the underlying environment.
        fields = (tc.LAST_STEP_VEHICLE_HALTING_NUMBER, tc.LAST_STEP_VEHICLE_ID_LIST)
        for lane in dict.fromkeys(lanes):
            domain.subscribe(lane, fields)

    def begin_tick(self, conn):
        self.lanes = conn.lane.getAllSubscriptionResults()
        self.vehicles = conn.vehicle.getAllSubscriptionResults()

    def ids(self, domain, lane):
        ids = self.lanes.get(lane, {}).get(tc.LAST_STEP_VEHICLE_ID_LIST)
        return domain.getLastStepVehicleIDs(lane) if ids is None else ids

    def read(self, domain, vehicle):
        values = self.vehicles.get(vehicle)
        if values is None and vehicle not in self.owned:
            # subscribe() returns the current tick immediately, including first entry.
            domain.subscribe(vehicle, (tc.VAR_SPEED, tc.VAR_ALLOWED_SPEED, tc.VAR_WAITING_TIME))
            self.owned.add(vehicle)
            values = domain.getSubscriptionResults(vehicle)
        values = values or {}
        speed = values.get(tc.VAR_SPEED)
        allowed = values.get(tc.VAR_ALLOWED_SPEED)
        wait = values.get(tc.VAR_WAITING_TIME)
        return (domain.getSpeed(vehicle) if speed is None else speed,
                domain.getAllowedSpeed(vehicle) if allowed is None else allowed,
                domain.getWaitingTime(vehicle) if wait is None else wait)

    def leave(self, domain, vehicle):
        if vehicle in self.owned:
            self.owned.remove(vehicle)
            # SUMO automatically removes subscriptions for arrived vehicles.
            if vehicle in self.vehicles:
                domain.unsubscribe(vehicle)

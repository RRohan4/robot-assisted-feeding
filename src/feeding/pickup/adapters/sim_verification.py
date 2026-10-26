"""Simulation-only outcome measurement, never used to choose motion targets."""
class PickupVerification:
    def __init__(self, simulation, minimum_rise=.04):
        self.sim = simulation
        self.minimum_rise = minimum_rise
        self._object = simulation.model.body('breadstick').id
        self._fingers = {simulation.model.body(n).id for n in ['gripper', 'moving_jaw_so101_v1']}
        self._initial_z = simulation.data.xpos[self._object, 2]
        self.samples = []

    def __call__(self):
        s = self.sim
        supports = set()
        for contact in s.data.contact:
            bodies = set(s.model.geom_bodyid[contact.geom])
            if self._object in bodies:
                supports.update(bodies & self._fingers)
        rise = float(s.data.xpos[self._object, 2]-self._initial_z)
        sample = {'rise_m': rise, 'both_fingers': supports == self._fingers}
        self.samples.append(sample)
        return rise >= self.minimum_rise and sample['both_fingers']

import math

from baseline import BaselineBot
from detectors import detector


class BaselineB(BaselineBot):
    def __init__(self, ship, locatorPos, alpha=0.1, rng=None):
        # start with a uniform belief in log space

        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive.")
        super().__init__(ship, locatorPos, detector("B", alpha=alpha), rng)
        # logs keep tiny beliefs from rounding to zero during updates
        initial = -math.log(len(ship.openCells))

        self.logProbabilities = {cell: initial for cell in ship.openCells}

    @property
    def probabilities(self):
        # turn log beliefs into ordinary probabilities

        return {cell: math.exp(value)
                for cell, value in self.logProbabilities.items()}

    def updateKnowledge(self, reading):
        # use the sensor reading to update and normalize the belief

        if reading not in ("Ping", "No Ping"):
            raise ValueError("Expected Ping or No Ping.")
        updated = {}

        for cell, prior in self.logProbabilities.items():
            if cell == self.position:

                continue
            distance = math.hypot(cell[0] - self.position[0],
                                  cell[1] - self.position[1])
            logPing = -self.detector.alpha * (distance - 1)
            if reading == "Ping":
                logLikelihood = logPing
            else:
                # expm1 keeps no ping accurate when ping is very close to 1
                noPing = -math.expm1(logPing)
                if noPing == 0:
                    continue
                logLikelihood = math.log(noPing)

            updated[cell] = prior + logLikelihood

        if not updated:
            raise ValueError("Detector reading contradicts all possible locations.")
        largest = max(updated.values())
        # shift by the largest log value so the normalization stays stable
        logTotal = math.log(sum(math.exp(value - largest)
                                for value in updated.values()))

        self.logProbabilities = {
            cell: (value - largest) - logTotal
            for cell, value in updated.items()
        }

    def chooseTarget(self, distances):
        # pick the most likely cell and break ties by distance

        highest = max(self.logProbabilities.values())
        ties = [cell for cell, value in self.logProbabilities.items()
                if value == highest]
        # among those cells, prefer the closest ones and break any leftover tie randomly
        nearest = min(distances[cell] for cell in ties)
        return self.rng.choice(sorted(cell for cell in ties
                                      if distances[cell] == nearest))

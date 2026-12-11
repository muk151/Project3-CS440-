import math

class detector:
    def __init__(self, detectorType, k=2, alpha= 0.1):
        # store the detector settings and its probability cache
        self.detectorType = detectorType
        self.k = k
        self.alpha = alpha
        self.probabilityCache = {}
    def inSquare(self, locatorPos, cell):
        # check if a cell is inside the type a sensor range
        rowDist = abs(locatorPos[0] - cell[0])
        colDist = abs(locatorPos[1] - cell[1])
        return rowDist <= self.k and colDist <= self.k
    def probDetails(self, locatorPos, cell):
        # cache ping and miss probabilities by distance
        if locatorPos == cell:
            return 0.0, 0.0, 0.0
        rowDist = abs(locatorPos[0] - cell[0])
        colDist = abs(locatorPos[1] - cell[1])
        key = (rowDist, colDist)
        if key not in self.probabilityCache:
            dist = math.hypot(rowDist, colDist)
            expo = -(self.alpha) * (dist - 1)
            pingProb = math.exp(expo)
            noPingProb = -math.expm1(expo)
            readingEntropy = 0.0
            for prob in (pingProb, noPingProb):
                if prob > 0:
                    readingEntropy -= prob * math.log(prob)
            self.probabilityCache[key] = (pingProb, noPingProb, readingEntropy)
        return self.probabilityCache[key]
    def pingProb(self, locatorPos, cell):
        # get the ping chance for the active detector type
        if self.detectorType == "A":
            if locatorPos == cell:
                return 0.0
            return float(self.inSquare(locatorPos, cell))
        return self.probDetails(locatorPos, cell)[0]
    def sense(self, locatorPos, lostPos, rng):
        # return a detector reading for the actual lost cell
        if locatorPos == lostPos:
            return "Found"
        if self.detectorType == "A":
            if self.inSquare(locatorPos, lostPos):
                return "Ping"
            return "No Ping"
        if rng.random() < self.pingProb(locatorPos, lostPos):
            return "Ping"
        return "No Ping"

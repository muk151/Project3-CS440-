import random
import sys
from pathlib import Path
import numpy as np 


def runEpisode(ship, start, lost, botClass, alpha, seed, pairId):
    bot = botClass(ship, start, alpha=alpha, rng=random.Random(seed))
    states = []
    size = ship.shipSize
    openMask = np.zeros((size,size), dtype=np.uint8)
    for row, col in ship.openCells:
        openMask[row,col] = 1
    while True:
        reading = bot.detector.sense(bot.position, lost, bot.rng)
        bot.detectorActions +=1
        if reading == "Found":
            break
        bot.updateKnowledge(reading)
        distances, parents = bot.shortestPaths()
        prob = np.zeros((size,size), dtype=np.float32)
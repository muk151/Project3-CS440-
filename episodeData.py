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
        for cell, value in bot.prob.items():
            prob[cell] = value
        distMap = np.zeros((size,size), dtype=np.uint16)
        for cell, value in distances.items():
            distMap[cell] = value

        states.append({"pairID": pairId, "position": bot.position, "position": bot.position, "openMask": openMask, "probability": prob, "distanceMap": distMap, "movesSoFar": bot.moves,"decision":len(states)})

        target = bot.chooseTarget(distances)
        path = []
        current = target
        while current != bot.position:
            path.append(current)
            current = parents[current]
        for cell in reversed(path):
            bot.position = cell
            bot.moves += 1

    for state in states:
        state["movesRemaining"] = bot.moves - state["movesSoFar"]
    return states, bot.moves, bot.detectorActions

def generateData(pairs=1000, size=30, alpha=0.1, seed=440):
    allStates = []
    summary = []
    shipMasks = []
    setup = random.Random(seed)
    for pairId in range(pairs):
        ship = generateShip(size, random.Random(setup.randrange(2**63)))
        openMask = np.zeros((size,size), dtype=np.uint8)
        for cell in ship.openCells:
            openMask[cell] = 1
        shipMasks.append(openMask)
        start,lost = setup.sample(sorted(ship.openCells), 2)
        sensorSeed = setup.randrange(2**63)
        row = {"pairId": pairId, "openCells": len(ship.openCells)}
        for name, botClass in (("baseline", BaselineB), ("improved", ImprovedB)):
            states, moves, readings = runEpisode(
                ship, start, lost, botClass, alpha, sensorSeed, pairId)
            for state in states:
                state["bot"] = name
            allStates.extend(states)
            row[name + "Moves"] = moves
            row[name + "Readings"] = readings
            row[name + "States"] = len(states)
        summary.append(row)
        if (pairId + 1) % 50 == 0:
            print(f"Generated {pairId + 1}/{pairs} matched episode pairs", flush=True)
    return allStates, summary, shipMasks

import random
import numpy as np 


def runEpisode(ship, start, lost, botClass, alpha, seed, pairId):
    bot = botClass(ship, start, alpha=alpha, rng=random.Random(seed))
    states = []
    size = ship.shipSize
    while True:
        reading = bot.detector.sense(bot.position, lost, bot.rng)
        bot.detectorActions +=1
        if reading == "Found":
            break
        bot.updateKnowledge(reading)
        distances, parents = bot.shortestPaths()
        prob = np.zeros((size,size), dtype=np.float32)
        for cell, value in bot.probabilities.items():
            prob[cell] = value
        distMap = np.zeros((size,size), dtype=np.uint16)
        for cell, value in distances.items():
            distMap[cell] = value

        # Record the updated posterior before the bot selects its next destination.
        states.append({
            "pairId": pairId,
            "position": bot.position,
            "probability": prob,
            "distanceMap": distMap,
            "movesSoFar": bot.moves,
            "decision": len(states),
        })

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


def recordsToDataset(states, shipMasks, size):
    """Convert episode records to arrays consumed by models.stateFeatures."""
    dataset = {
        "pairId": np.asarray([state["pairId"] for state in states], dtype=np.int32),
        "bot": np.asarray([state["bot"] for state in states]),
        "position": np.asarray(
            [state["position"] for state in states], dtype=np.int16
        ).reshape((-1, 2)),
        "probability": np.asarray(
            [state["probability"] for state in states], dtype=np.float32
        ).reshape((-1, size, size)),
        "distanceMap": np.asarray(
            [state["distanceMap"] for state in states], dtype=np.uint16
        ).reshape((-1, size, size)),
        "movesSoFar": np.asarray(
            [state["movesSoFar"] for state in states], dtype=np.int32
        ),
        "decision": np.asarray(
            [state["decision"] for state in states], dtype=np.int32
        ),
        "movesRemaining": np.asarray(
            [state["movesRemaining"] for state in states], dtype=np.int32
        ),
        "shipMasks": np.asarray(shipMasks, dtype=np.uint8).reshape((-1, size, size)),
    }
    return dataset


def _defaultBotClasses():
    try:
        from Bot3 import BaselineB
        from Bot4 import ImprovedB
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Default bots require the Project 2 baseline and detector modules. "
            "Make those modules importable or pass botClasses explicitly."
        ) from error
    return {"baseline": BaselineB, "improved": ImprovedB}


def generateData(pairs=1000, size=30, alpha=0.1,seed=440, *, shipFactory=None, botClasses=None,):
    if shipFactory is None:
        raise ValueError(
            "shipFactory is required; pass the Project 2 ship-generation "
            "function explicitly."
        )
    if pairs < 1:
        raise ValueError("pairs must be at least 1.")
    if size < 1:
        raise ValueError("size must be at least 1.")
    if botClasses is None:
        botClasses = _defaultBotClasses()
    if set(botClasses) != {"baseline", "improved"}:
        raise ValueError(
            "botClasses must contain exactly 'baseline' and 'improved'."
        )

    allStates = []
    summary = []
    shipMasks = []
    setup = random.Random(seed)
    for pairId in range(pairs):
        ship = shipFactory(size, random.Random(setup.randrange(2**63)))
        if ship.shipSize != size:
            raise ValueError(
                f"shipFactory returned a {ship.shipSize}x{ship.shipSize} ship; "
                f"expected {size}x{size}."
            )
        openMask = np.zeros((size,size), dtype=np.uint8)
        for cell in ship.openCells:
            openMask[cell] = 1
        shipMasks.append(openMask)
        start,lost = setup.sample(sorted(ship.openCells), 2)
        sensorSeed = setup.randrange(2**63)
        row = {"pairId": pairId, "openCells": len(ship.openCells)}
        for name, botClass in botClasses.items():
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
    return recordsToDataset(allStates, shipMasks, size), summary

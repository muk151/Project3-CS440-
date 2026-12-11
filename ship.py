from collections import deque
import random

movements = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]


def gridNeighbors(cell, dimensions=(10, 10)):
    # list the in-bounds neighbors in move order
    row = cell[0]
    col = cell[1]
    neighbors = []

    for rowChange, colChange in movements:
        newRow = row + rowChange
        newCol = col + colChange

        if 0 <= newRow < dimensions[0] and 0 <= newCol < dimensions[1]:
            neighbors.append((newRow, newCol))

    return neighbors


class Ship:
    def __init__(self, openCells, dimensions, shipSize):
        # store the layout and its open cells
        self.openCells = set(openCells)
        self.dimensions = dimensions
        self.shipSize = shipSize

    def inBounds(self, cell):
        # check if a position fits inside the ship
        row = cell[0]
        col = cell[1]
        rowIsValid = 0 <= row < self.dimensions[0]
        colIsValid = 0 <= col < self.dimensions[1]
        return rowIsValid and colIsValid

    def neighbors(self, cell):
        # get nearby cells whether they are open or blocked
        return gridNeighbors(cell, self.dimensions)

    def openNeighbors(self, cell):
        # keep only neighbors the bot can walk through
        result = []
        for neighbor in self.neighbors(cell):
            if neighbor in self.openCells:
                result.append(neighbor)
        return result

    def isConnected(self, cells):
        # check that the requested cells form one connected region
        cells = set(cells)
        if not cells:
            return False

        start = next(iter(cells))
        visited = {start}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbor in self.openNeighbors(current):
                if neighbor in cells and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return len(visited) == len(cells)


def openNeighborsCount(cell, openCells, dimensions):
    # count the open cells next to a position
    count = 0
    for neighbor in gridNeighbors(cell, dimensions):
        if neighbor in openCells:
            count += 1
    return count


def findBlockedCellNeighbors(openCells, dimensions):
    # find blocked cells that would add one new connection
    possibleOpenNeighbors = []
    for row in range(dimensions[0]):
        for col in range(dimensions[1]):
            cell = (row, col)
            blockedCell = cell not in openCells
            if blockedCell:
                numOpenNeighbors = openNeighborsCount(cell, openCells, dimensions)
                if numOpenNeighbors == 1:
                    possibleOpenNeighbors.append(cell)
    return possibleOpenNeighbors


def deadEndCells(openCells, dimensions):
    # find open cells with just one exit
    deadEndCells = []
    for cell in openCells:
        numOpenNeighbors = openNeighborsCount(cell, openCells, dimensions)
        if numOpenNeighbors == 1:
            deadEndCells.append(cell)
    return deadEndCells


def closedNeighbors(openCells, cell, dimensions):
    # list the nearby cells that are blocked
    closedNeighbors = []
    for neighbor in gridNeighbors(cell, dimensions):
        if neighbor not in openCells:
            closedNeighbors.append(neighbor)
    return closedNeighbors


def generateShip(sizeOfShip, rng=None):
    # grow a connected ship and open some of its dead ends
    dimensions = (sizeOfShip, sizeOfShip)

    if rng is None:
        rng = random.Random()

    startRow = rng.randint(1, sizeOfShip - 2)
    startCol = rng.randint(1, sizeOfShip - 2)
    startCell = (startRow, startCol)

    openCells = {startCell}
    potentialCandidates = findBlockedCellNeighbors(openCells, dimensions)

    while len(potentialCandidates) > 0:
        cellChosen = rng.choice(potentialCandidates)
        openCells.add(cellChosen)
        potentialCandidates = findBlockedCellNeighbors(openCells, dimensions)

    currentDeadEndCells = deadEndCells(openCells, dimensions)
    originalDeadEndCells = len(currentDeadEndCells)
    maxDeadEndCells = originalDeadEndCells / 2

    while len(currentDeadEndCells) > maxDeadEndCells:
        deadEndCellsAllowed = []

        for deadEndCell in currentDeadEndCells:
            adjacentNeighbors = closedNeighbors(openCells, deadEndCell, dimensions)
            if len(adjacentNeighbors) > 0:
                deadEndCellsAllowed.append(deadEndCell)

        if len(deadEndCellsAllowed) == 0:
                break

        deadEndCellChosen = rng.choice(deadEndCellsAllowed)
        adjacentNeighbors = closedNeighbors(openCells, deadEndCellChosen, dimensions)
        cellToBeOpened = rng.choice(sorted(adjacentNeighbors))
        openCells.add(cellToBeOpened)
        currentDeadEndCells = deadEndCells(openCells, dimensions)

    return Ship(openCells, dimensions, sizeOfShip)

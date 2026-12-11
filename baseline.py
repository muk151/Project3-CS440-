"""Shared movement and action accounting for the two baseline bots."""

from collections import deque
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class SearchResult:

    position: tuple[int, int]
    moves: int
    detectorActions: int
    moveCost: float = 1

    @property
    def cost(self):
        # combine the movement and detector costs

        return self.moveCost * self.moves + 0.5 * self.detectorActions


class BaselineBot:
    def __init__(self, ship, locatorPos, sensor, rng=None):
        # set up the bot and check the ship is connected

        if locatorPos not in ship.openCells:
            raise ValueError("The locator must start in an open cell.")
        self.ship = ship
        self.position = locatorPos
        self.detector = sensor
        self.rng = rng if rng is not None else random.Random()
        self.moves = 0
        self.detectorActions = 0

        distances, _ = self.shortestPaths()
        if len(distances) != len(ship.openCells):
            raise ValueError("All open cells must be connected.")

    def shortestPaths(self):
        # find shortest paths from the current cell with bfs
        # distances count steps, and parents remember how we reached each cell
        distances = {self.position: 0}
        parents = {self.position: None}
        queue = deque([self.position])
        while queue:
            current = queue.popleft()

            for neighbor in self.ship.openNeighbors(current):
                if neighbor not in distances:

                    distances[neighbor] = distances[current] + 1
                    parents[neighbor] = current
                    queue.append(neighbor)
        return distances, parents

    def run(self, lostPos):
        # sense and move until the detector finds the lost bot

        if lostPos not in self.ship.openCells:
            raise ValueError("LostBot must be in an open cell.")
        if self.detectorActions:
            raise ValueError("Create a new bot for each search.")

        while True:
            reading = self.detector.sense(self.position, lostPos, self.rng)
            self.detectorActions += 1
            if reading == "Found":
                return SearchResult(self.position, self.moves, self.detectorActions,
                                    getattr(self, "moveCost", 1))


            self.updateKnowledge(reading)
            distances, parents = self.shortestPaths()
            target = self.chooseTarget(distances)
            path = []
            current = target
            # standard BFS path reconstruction: follow parent links back to the start

            while current != self.position:
                path.append(current)
                current = parents[current]

            for cell in reversed(path):
                self.position = cell
                self.moves += 1

    def updateKnowledge(self, reading):
        # let each bot define how it updates its belief

        raise NotImplementedError

    def chooseTarget(self, distances):
        # let each bot define how it picks a destination

        raise NotImplementedError

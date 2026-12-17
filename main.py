#!/usr/bin/env python3
"""Maze shortest paths by bit-parallel BFS, with a corridor fallback.

Each maze becomes one Python big integer, one bit per input byte: set
exactly when that byte is an open cell ('.', 'S' or 'E'); walls and the
newline at each row end are zero bits.  A whole BFS frontier is then a
single integer, and expanding it one step in all four directions is
four shifts and an OR, executed in C over the machine words of the
integer instead of cell by cell in Python.  Keeping the newline bytes
in the layout means a left/right shift off the end of a row lands on a
newline's zero bit, never on the next row, so no column masking is
needed.  One spare mask holds the open cells not yet reached, so each
layer is just: expand, intersect with the spare mask, strike the new
frontier out of it.

Bit-parallel layers cost the same however narrow the frontier is, so a
small maze whose path winds far beyond its Manhattan distance (a
corridor maze, where almost every open cell lies on the one route) is
cheaper cell by cell.  When a small maze's search depth passes four
times the Manhattan distance without reaching the exit, the search
restarts as a plain queue BFS over a pre-marked wall map; the wasted
bit-parallel layers are bounded and tiny at that size.  Measured on
the practice file: bit-parallel alone ~51 ms, queue alone ~63 ms,
this hybrid ~45 ms for all six mazes.
"""
import os
import sys
from glob import glob

# Byte translation tables: open cells -> '1' / walls -> '0' for the
# bit-packed mask, and walls/newlines -> 1 for the queue fallback's map.
OPEN_BITS = bytes(49 if chr(c) in ".SE" else 48 for c in range(256))
WALL_MARK = bytes(1 if chr(c) in "#\n" else 0 for c in range(256))


def solve_queue(maze, stride, start_at, goal_at):
    """Plain level-by-level queue BFS over the raw bytes."""
    size = len(maze)
    seen = bytearray(maze.translate(WALL_MARK))
    seen[start_at] = 1
    queue = [start_at]
    append = queue.append
    head = 0
    depth = 0
    while head < len(queue):
        depth += 1
        level_end = len(queue)
        while head < level_end:
            cell = queue[head]
            head += 1
            nxt = cell - 1
            if nxt >= 0 and not seen[nxt]:
                if nxt == goal_at:
                    return depth
                seen[nxt] = 1
                append(nxt)
            nxt = cell + 1
            if nxt < size and not seen[nxt]:
                if nxt == goal_at:
                    return depth
                seen[nxt] = 1
                append(nxt)
            nxt = cell - stride
            if nxt >= 0 and not seen[nxt]:
                if nxt == goal_at:
                    return depth
                seen[nxt] = 1
                append(nxt)
            nxt = cell + stride
            if nxt < size and not seen[nxt]:
                if nxt == goal_at:
                    return depth
                seen[nxt] = 1
                append(nxt)
    return -1


def solve_maze(maze):
    """Shortest S->E move count in one maze's raw bytes, or -1."""
    width = maze.find(b"\n")
    if width < 0:
        width = len(maze)
    stride = width + 1  # one input row, newline included
    size = len(maze)
    start_at = maze.find(b"S")
    goal_at = maze.find(b"E")

    # Bit i of the mask (from the left) is input byte i, so byte i sits
    # at bit position size-1-i of the integer.
    spare = int(maze.translate(OPEN_BITS), 2)
    start = 1 << (size - 1 - start_at)
    goal = 1 << (size - 1 - goal_at)
    spare ^= start
    front = start
    depth = 0

    # Corridor guard: only small mazes can repay a queue restart, and
    # only once the route proves far longer than the Manhattan bound.
    start_row, start_col = divmod(start_at, stride)
    goal_row, goal_col = divmod(goal_at, stride)
    manhattan = abs(start_row - goal_row) + abs(start_col - goal_col)
    corridor_limit = 4 * manhattan + 100 if size <= 50000 else -1

    while True:
        front = ((front << 1) | (front >> 1)
                 | (front << stride) | (front >> stride)) & spare
        if not front:
            return -1
        depth += 1
        if front & goal:
            return depth
        spare ^= front
        if depth == corridor_limit:
            return solve_queue(maze, stride, start_at, goal_at)


def solve_bytes(data):
    answers = [str(solve_maze(maze)) for maze in data.split(b"\n\n")]
    return "\n".join(answers) + "\n"


def main():
    inputs = sorted(glob("/input/*.in"))
    if inputs:
        os.makedirs("/output", exist_ok=True)
        for path in inputs:
            with open(path, "rb") as f:
                answer = solve_bytes(f.read())
            name = os.path.basename(path)[:-3] + ".out"
            with open(os.path.join("/output", name), "w") as f:
                f.write(answer)
    else:  # hand-run sample: stdin -> stdout
        sys.stdout.write(solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()

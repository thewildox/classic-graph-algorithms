"""
graphlib.py — A clean Python library for fundamental graph algorithms.

Algorithms included:
  - BFS (Breadth-First Search)
  - DFS (Depth-First Search)
  - Shortest path in unweighted graphs (via BFS)
  - Dijkstra's algorithm (non-negative weights)
  - Topological sort (Kahn's algorithm + DFS-based)

Graph representation:
  Adjacency list as a dict: { node: [(neighbor, weight), ...] }
  For unweighted graphs, weight is omitted: { node: [neighbor, ...] }

All functions accept both formats where relevant.
"""

from collections import deque
import heapq



#  Graph helpers
def make_graph(edges, directed=True, weighted=False):
    """
    Build an adjacency-list graph from an edge list.

    Parameters
    ----------
    edges    : list of (u, v) or (u, v, weight) tuples
    directed : if False, adds edges in both directions
    weighted : if True, stores (neighbor, weight) pairs;
               otherwise stores plain neighbor values

    Returns
    -------
    dict  { node: [neighbor, ...] }  or  { node: [(neighbor, weight), ...] }

    Examples
    --------
    >>> g = make_graph([(0,1),(1,2),(0,2)], directed=False)
    >>> g
    {0: [1, 2], 1: [0, 2], 2: [1, 0]}

    >>> wg = make_graph([(0,1,4),(1,2,3)], directed=True, weighted=True)
    >>> wg
    {0: [(1, 4)], 1: [(2, 3)], 2: []}
    """
    graph = {}

    def _add(u, v, w=None):
        if u not in graph:
            graph[u] = []
        if v not in graph:
            graph[v] = []
        graph[u].append((v, w) if weighted else v)

    for edge in edges:
        if weighted:
            u, v, w = edge
            _add(u, v, w)
            if not directed:
                _add(v, u, w)
        else:
            u, v = edge
            _add(u, v)
            if not directed:
                _add(v, u)

    return graph



#  BFS — Breadth-First Search
def bfs(graph, start):
    """
    Traverse a graph breadth-first from *start*.

    Parameters
    ----------
    graph : unweighted adjacency list  { node: [neighbor, ...] }
    start : starting node

    Returns
    -------
    list  — nodes in BFS visit order

    Example
    -------
    >>> g = make_graph([(0,1),(0,2),(1,3),(2,3)], directed=False)
    >>> bfs(g, 0)
    [0, 1, 2, 3]
    """
    visited = {start}
    queue   = deque([start])
    order   = []

    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return order


#  DFS — Depth-First Search
def dfs(graph, start, iterative=False):
    """
    Traverse a graph depth-first from *start*.

    Parameters
    ----------
    graph     : unweighted adjacency list  { node: [neighbor, ...] }
    start     : starting node
    iterative : use an explicit stack instead of recursion (avoids
                Python's recursion limit on very large graphs)

    Returns
    -------
    list  — nodes in DFS visit order

    Example
    -------
    >>> g = make_graph([(0,1),(0,2),(1,3),(2,3)], directed=False)
    >>> dfs(g, 0)
    [0, 1, 3, 2]
    """
    if iterative:
        return _dfs_iterative(graph, start)
    visited = []
    seen    = set()
    _dfs_recursive(graph, start, seen, visited)
    return visited


def _dfs_recursive(graph, node, seen, visited):
    seen.add(node)
    visited.append(node)
    for neighbor in graph.get(node, []):
        if neighbor not in seen:
            _dfs_recursive(graph, neighbor, seen, visited)


def _dfs_iterative(graph, start):
    seen    = set()
    stack   = [start]
    visited = []
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        visited.append(node)
        # Push in reverse so left-most neighbour is processed first
        for neighbor in reversed(graph.get(node, [])):
            if neighbor not in seen:
                stack.append(neighbor)
    return visited


#  Shortest path — unweighted (BFS)
def shortest_path_unweighted(graph, start, end):
    """
    Find the shortest path between *start* and *end* in an **unweighted**
    graph (each edge has cost 1).  Uses BFS.

    Parameters
    ----------
    graph : unweighted adjacency list  { node: [neighbor, ...] }
    start : source node
    end   : target node

    Returns
    -------
    list  — the shortest path as a list of nodes, or [] if unreachable

    Example
    -------
    >>> g = make_graph([(0,1),(1,2),(0,3),(3,2)], directed=True)
    >>> shortest_path_unweighted(g, 0, 2)
    [0, 1, 2]
    """
    if start == end:
        return [start]

    parent = {start: None}
    queue  = deque([start])

    while queue:
        node = queue.popleft()
        for neighbor in graph.get(node, []):
            if neighbor not in parent:
                parent[neighbor] = node
                if neighbor == end:
                    return _reconstruct(parent, start, end)
                queue.append(neighbor)

    return []   # unreachable


def _reconstruct(parent, start, end):
    path = []
    node = end
    while node != start:
        path.append(node)
        node = parent.get(node)
        if node is None:
            return []   # disconnected
    path.append(start)
    path.reverse()
    return path



#  Dijkstra's algorithm
def dijkstra(graph, start, end=None):
    """
    Single-source shortest paths in a **weighted** graph with
    non-negative edge weights.  Uses a min-heap.

    Parameters
    ----------
    graph : weighted adjacency list  { node: [(neighbor, weight), ...] }
    start : source node
    end   : (optional) if given, stop early and return the single path

    Returns
    -------
    If *end* is None:
        (dist, prev)
          dist  — dict of { node: shortest distance from start }
          prev  — dict of { node: previous node on shortest path }

    If *end* is provided:
        (distance, path)
          distance — total cost (float('inf') if unreachable)
          path     — list of nodes ([] if unreachable)

    Examples
    --------
    >>> wg = make_graph([(0,1,1),(0,2,4),(1,2,2),(1,3,5),(2,3,1)],
    ...                 directed=True, weighted=True)
    >>> dist, _ = dijkstra(wg, 0)
    >>> dist
    {0: 0, 1: 1, 2: 3, 3: 4}

    >>> cost, path = dijkstra(wg, 0, end=3)
    >>> cost, path
    (4, [0, 1, 2, 3])
    """
    dist = {start: 0}
    prev = {}
    heap = [(0, start)]   # (cost, node)
    visited = set()

    while heap:
        cost, node = heapq.heappop(heap)

        if node in visited:
            continue
        visited.add(node)

        if end is not None and node == end:
            break

        for neighbor, weight in graph.get(node, []):
            if weight < 0:
                raise ValueError(
                    f"Negative weight {weight} on edge ({node} → {neighbor}). "
                    "Use Bellman-Ford for negative weights."
                )
            new_cost = cost + weight
            if new_cost < dist.get(neighbor, float("inf")):
                dist[neighbor] = new_cost
                prev[neighbor] = node
                heapq.heappush(heap, (new_cost, neighbor))

    if end is not None:
        d = dist.get(end, float("inf"))
        path = _reconstruct(prev, start, end) if d < float("inf") else []
        return d, path

    return dist, prev



#  Topological Sort
def topological_sort(graph, method="kahn"):
    """
    Topological ordering of a **directed acyclic graph** (DAG).

    Parameters
    ----------
    graph  : unweighted directed adjacency list  { node: [neighbor, ...] }
    method : "kahn" (BFS / Kahn's algorithm, default)
             "dfs"  (DFS-based, post-order reversal)

    Returns
    -------
    list  — nodes in topological order

    Raises
    ------
    ValueError  if the graph contains a cycle

    Examples
    --------
    >>> dag = make_graph([(5,2),(5,0),(4,0),(4,1),(2,3),(3,1)], directed=True)
    >>> topological_sort(dag)
    [4, 5, 0, 2, 3, 1]
    """
    if method == "kahn":
        return _topo_kahn(graph)
    elif method == "dfs":
        return _topo_dfs(graph)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'kahn' or 'dfs'.")


def _topo_kahn(graph):
    """Kahn's algorithm: repeatedly remove nodes with in-degree 0."""
    # Ensure every node appears in in_degree (including sinks)
    in_degree = {n: 0 for n in graph}
    for node in graph:
        for neighbor in graph[node]:
            if neighbor not in in_degree:
                in_degree[neighbor] = 0
            in_degree[neighbor] += 1

    queue  = deque(n for n, d in in_degree.items() if d == 0)
    result = []

    while queue:
        node = queue.popleft()
        result.append(node)
        for neighbor in graph.get(node, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(in_degree):
        raise ValueError("Graph contains a cycle — topological sort is undefined.")

    return result


def _topo_dfs(graph):
    """DFS-based topological sort via post-order reversal."""
    # Collect all nodes (including sinks not in graph keys)
    all_nodes = set(graph)
    for neighbors in graph.values():
        all_nodes.update(neighbors)

    WHITE, GRAY, BLACK = 0, 1, 2
    color  = {n: WHITE for n in all_nodes}
    result = []

    def visit(node):
        color[node] = GRAY
        for neighbor in graph.get(node, []):
            if color[neighbor] == GRAY:
                raise ValueError("Graph contains a cycle — topological sort is undefined.")
            if color[neighbor] == WHITE:
                visit(neighbor)
        color[node] = BLACK
        result.append(node)

    for node in all_nodes:
        if color[node] == WHITE:
            visit(node)

    result.reverse()
    return result


#  Quick demo
if __name__ == "__main__":
    print("=" * 55)
    print("  graphlib.py  —  Graph Algorithms Demo")
    print("=" * 55)

    # Unweighted undirected graph
    #   0 - 1 - 3
    #   |       |
    #   2 ------+
    ug = make_graph([(0,1),(1,3),(0,2),(2,3)], directed=False)

    print("\n[BFS from 0]")
    print(bfs(ug, 0))

    print("\n[DFS from 0 — recursive]")
    print(dfs(ug, 0))

    print("\n[DFS from 0 — iterative]")
    print(dfs(ug, 0, iterative=True))

    print("\n[Shortest path (unweighted): 0 → 3]")
    print(shortest_path_unweighted(ug, 0, 3))

    # Weighted directed graph
    #   0 -1→ 1 -2→ 2 -1→ 3
    #   └──4──────────────┘
    wg = make_graph(
        [(0,1,1),(0,2,4),(1,2,2),(1,3,5),(2,3,1)],
        directed=True, weighted=True
    )

    print("\n[Dijkstra from 0 — all distances]")
    dist, _ = dijkstra(wg, 0)
    print(dist)

    print("\n[Dijkstra — shortest path 0 → 3]")
    cost, path = dijkstra(wg, 0, end=3)
    print(f"  cost={cost}, path={path}")

    # DAG for topological sort
    #   5 → 2 → 3 → 1
    #   5 → 0 ←── 4
    #         4 → 1
    dag = make_graph(
        [(5,2),(5,0),(4,0),(4,1),(2,3),(3,1)], directed=True
    )

    print("\n[Topological Sort — Kahn's]")
    print(topological_sort(dag, method="kahn"))

    print("\n[Topological Sort — DFS]")
    print(topological_sort(dag, method="dfs"))

    print()

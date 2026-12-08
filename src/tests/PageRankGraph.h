#ifndef PIMSIM_TEST_PAGERANK_GRAPH_H
#define PIMSIM_TEST_PAGERANK_GRAPH_H

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// SNAP graph loading and FP64 Jacobi reference from main (0efb9a4).
namespace PageRankGraph
{
using Edge = std::pair<uint32_t, uint32_t>;
struct Graph
{
    uint32_t nodes = 0;
    std::vector<uint32_t> rowPtr, sources, degree;
};
inline Graph buildGraph(uint32_t n, const std::vector<Edge>& edges)
{
    if (!n) throw std::invalid_argument("PageRank needs at least one vertex");
    Graph g; g.nodes = n; g.rowPtr.assign(n + 1, 0); g.degree.assign(n, 0);
    for (auto e : edges)
    {
        if (e.first >= n || e.second >= n) throw std::invalid_argument("Invalid graph endpoint");
        ++g.degree[e.first]; ++g.rowPtr[e.second + 1];
    }
    std::partial_sum(g.rowPtr.begin(), g.rowPtr.end(), g.rowPtr.begin());
    auto cursor = g.rowPtr;
    g.sources.resize(edges.size());
    for (auto e : edges) g.sources[cursor[e.second]++] = e.first;
    return g;
}
inline Graph loadGraph(const std::string& path)
{
    std::ifstream stream(path);
    if (!stream) throw std::invalid_argument("Cannot open graph: " + path);
    std::vector<Edge> edges;
    std::vector<uint32_t> ids;
    std::string line;
    uint64_t expectedNodes = 0, expectedEdges = 0;
    while (std::getline(stream, line))
    {
        if (line.empty()) continue;
        if (line[0] == '#')
        {
            if (line.find("# Nodes:") == 0)
            {
                std::istringstream header(line);
                std::string token;
                header >> token >> token >> expectedNodes >> token >> expectedEdges;
            }
            continue;
        }
        uint64_t from, to;
        std::string extra;
        std::istringstream row(line);
        if (!(row >> from >> to) || row >> extra || from > UINT32_MAX || to > UINT32_MAX)
            throw std::invalid_argument("Malformed directed edge: " + line);
        edges.emplace_back(from, to); ids.push_back(from); ids.push_back(to);
    }
    std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if ((expectedNodes && ids.size() != expectedNodes) ||
        (expectedEdges && edges.size() != expectedEdges))
        throw std::invalid_argument("Graph counts do not match SNAP header (isolated IDs need an explicit vertex list)");
    if (ids.size() > UINT32_MAX || edges.size() > UINT32_MAX)
        throw std::invalid_argument("Graph exceeds 32-bit CSR capacity");
    // Ascending original IDs define row order; retain all edges, directions and self-links.
    std::map<uint32_t, uint32_t> remap;
    for (uint32_t i = 0; i < ids.size(); ++i) remap[ids[i]] = i;
    for (auto& edge : edges) edge = {remap.at(edge.first), remap.at(edge.second)};
    return buildGraph(ids.size(), edges);
}
inline std::vector<double> referenceStep(const Graph& g, const std::vector<double>& old, double damping)
{
    double dangling = 0;
    for (uint32_t i = 0; i < g.nodes; ++i) if (!g.degree[i]) dangling += old[i];
    std::vector<double> next(g.nodes, (1.0 - damping + damping * dangling) / g.nodes);
    for (uint32_t row = 0; row < g.nodes; ++row)
        for (uint32_t j = g.rowPtr[row]; j < g.rowPtr[row + 1]; ++j)
        {
            const auto source = g.sources[j];
            next[row] += damping * old[source] / g.degree[source];
        }
    return next;
}
}
#endif

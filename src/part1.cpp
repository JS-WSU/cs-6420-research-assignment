#include <fstream>
#include <iostream>
#include <vector>
#include <utility>
#include <algorithm>

#include "alg_graphs.h"

using namespace std;

// Credibility levels for different types of web pages (from 0 to 1 since probability)
struct Credibility {
    double score;
    string label;
};

const Credibility GOVERNMENT = {1.0, "Government"}; // official government sites (.gov)
const Credibility ACADEMIC = {0.9, "Academic"};   // university, peer-reviewed papers (.edu)
const Credibility COMMERCIAL = {0.7, "Commercial"}; // major company websites (.com)
const Credibility PUBLIC = {0.5, "Public"};     // news, general public information (.org, .net)
const Credibility PERSONAL = {0.3, "Personal"};   // personal blogs or unknown authors
const Credibility SCAM = {0.1, "Scam"};       // spam, fake, or untrusted sources

/******************************************************************************
 *  @param dg Directed graph
 *  @param dampingFactor Used to model teleporting or random surfing in order
 * to prevent sink nodes from absorbing all rank
 *  @param max_iter Maximum number of iterations
 *  @returns A pair containing the vector of PageRank values and the number of iterations performed
 *  @note Nodes are web pages and edges are hyperlinks. Selection
 * is similar to clicking on links, with a probability of jumping to a random page.
 *  @details Implementation of the PageRank algorithm for directed graphs. Formula:
 * PR(A) = \frac{1-d}{N} + d \sum_{B \in M(A)} \frac{PR(B)}{L(B)}. This formula
 * basically adds the probability of teleporting to any page plus probability
 * of incoming edges of current page.
 ******************************************************************************/
pair<vector<double>, int> PageRank(const Digraph &dg, double dampingFactor = 0.85, int max_iter = 100, double epsilon = 1e-6)
{

    int noOfVertices = dg.BaseGraph::V();

    // initial rank: all nodes (pages) equal probability of being visited (clicked)
    vector<double> rank(noOfVertices, 1.0 / noOfVertices);

    int iter;

    // Keep updating ranks from previous until iterations reached
    for (iter = 0; iter < max_iter; iter++)
    {

        vector<double> new_rank(noOfVertices, (1.0 - dampingFactor) / noOfVertices);

        // Get total probabilties of sink nodes to distribute
        double sinkRank = 0.0;
        for (int v = 0; v < noOfVertices; v++)
        {
            if (dg.out_degree(v) == 0)
                sinkRank += rank[v];
        }

        // Distribute sink rank evenly
        for (int i = 0; i < noOfVertices; i++)
        {
            new_rank[i] += dampingFactor * sinkRank / noOfVertices;
        }

        // Handle distribution of rank for nodes with outgoing edges
        for (int v = 0; v < noOfVertices; v++)
        {
            int outDeg = dg.out_degree(v);

            // Skip sink nodes since no other hyperlink to follow (no contribution)
            if (outDeg == 0)
                continue;

            // Share of rank to distribute to adjacent nodes, more means less impact
            double share = rank[v] / outDeg;

            // Distribute rank to adjacent nodes
            for (int w : dg.adj(v))
            {
                new_rank[w] += dampingFactor * share;
            }
        }

        // Compute maximum change from original to new rank
        double max_change = 0.0;
        for (int i = 0; i < noOfVertices; i++)
            max_change = max(max_change, abs(new_rank[i] - rank[i]));

        // Stop if converged (change in new rank very small)
        if (max_change < epsilon)
            break;

        rank = new_rank;
    }

    return {rank, iter};
}

/******************************************************************************
 *  @param dg Directed graph
 *  @param credibility Vector of pairs containing credibility scores for each node
 *  (0-1) and their labels
 *  @param dampingFactor Used to model teleporting or random surfing in order
 * to prevent sink nodes from absorbing all rank
 *  @param max_iter Maximum number of iterations
 *  @returns A pair containing the vector of PageRank values and the number of iterations performed
 *  @note Uses credibility scores to weight the rank distribution
 *  @details Implementation of the PageRank algorithm for directed graphs. Formula:
 * PR(A) = \frac{1-d}{N} + d \sum_{B \in M(A)} \frac{PR(B)}{L(B)}. This formula
 * basically adds the probability of teleporting to any page plus probability
 * of incoming edges of current page.
 ******************************************************************************/
pair<vector<double>, int> PageRankWeighted(const Digraph &dg, const vector<Credibility> &credibility, double dampingFactor = 0.85, int max_iter = 100, double epsilon = 1e-6)
{

    int noOfVertices = dg.BaseGraph::V();

    // initial rank: all nodes (pages) equal probability of being visited (clicked)
    vector<double> rank(noOfVertices, 1.0 / noOfVertices);

    int iter;

    // Keep updating ranks from previous until iterations reached
    for (iter = 0; iter < max_iter; iter++)
    {

        vector<double> new_rank(noOfVertices, (1.0 - dampingFactor) / noOfVertices);

        // Get total probabilties of sink nodes to distribute
        double sinkRank = 0.0;
        for (int v = 0; v < noOfVertices; v++)
        {
            if (dg.out_degree(v) == 0)
                sinkRank += rank[v];
        }

        // Distribute sink rank evenly
        for (int i = 0; i < noOfVertices; i++)
        {
            new_rank[i] += dampingFactor * sinkRank / noOfVertices;
        }

        // Handle distribution of rank for nodes with outgoing edges
        for (int v = 0; v < noOfVertices; v++)
        {
            int outDeg = dg.out_degree(v);

            // Skip sink nodes since no other hyperlink to follow (no contribution)
            if (outDeg == 0)
                continue;

            // Share of rank to distribute to adjacent nodes, more means less impact
            double share = rank[v] / outDeg;

            // Distribute rank to adjacent nodes
            for (int w : dg.adj(v))
            {
                new_rank[w] += dampingFactor * share * credibility[w].score;
            }
        }

        // Normalize so sum(rank) == 1
        double sum_rank = 0.0;
        for (double r : new_rank)
        {
            sum_rank += r;
        }

        // divide each rank by sum to normalize to 1
        for (double &r : new_rank)
        {
            r /= sum_rank;
        }

        // Compute maximum change from original to new rank
        double max_change = 0.0;
        for (int i = 0; i < noOfVertices; i++)
            max_change = max(max_change, abs(new_rank[i] - rank[i]));

        // Stop if converged (change in new rank very small)
        if (max_change < epsilon)
            break;

        rank = new_rank;
    }

    return {rank, iter};
}

/******************************************************************************
 *  @param rank Takes in vector of PageRank values to be sorted and printed
 *  @param credibility Vector of pairs containing credibility scores for each node
 *  (0-1) and their labels
 *  @note Sorted in descending order
 *  @details Sorts the PageRank values in descending order but also needs to
 * keep track of the node indices which is by creating pairs of (node, rank)
 ******************************************************************************/
void printRanksSorted(const vector<double> &rank, const vector<Credibility>& credibility)
{

    vector<pair<int, double>> indexed;

    // Create pairs of node and rank to be sorted
    for (int i = 0; i < rank.size(); i++)
    {
        indexed.push_back({i, rank[i]});
    }

    // Use built-in sort with comparator lambda for descending order
    sort(indexed.begin(), indexed.end(),
         [](const pair<int, double> &a, const pair<int, double> &b)
         {
             return a.second > b.second;
         });

    cout << "Ranks sorted in descending order:" << endl;

    for (auto &[node, value] : indexed)
    {
        cout << "Node " << node << " (" << credibility[node].label << "): " << value << endl;
    }

    cout << endl;
}

int main()
{
    Digraph dg(8);

    // Viral cluster
    dg.add_edge(1, 0);
    dg.add_edge(2, 0);
    dg.add_edge(3, 0);
    dg.add_edge(4, 0);

    // Credible cluster
    dg.add_edge(6, 5);
    dg.add_edge(7, 5);

    // Cross linking
    dg.add_edge(0, 5);
    dg.add_edge(5, 0);

    // Extra linking
    dg.add_edge(0, 1);
    dg.add_edge(1, 2);
    dg.add_edge(2, 3);
    dg.add_edge(4, 6);
    dg.add_edge(7, 4);

    // Apply weighted nodes
    vector<Credibility> credibility = {
        SCAM,       // 0 -  viral deceptive unknown site
        PUBLIC,     // 1 -  fundraiser site
        PUBLIC,     // 2 -  news site
        COMMERCIAL, // 3 -  shopping site
        PERSONAL,     // 4 -  blog site
        GOVERNMENT, // 5 - official government site (military)
        ACADEMIC,   // 6 - conference paper
        ACADEMIC    // 7 - university research page
    };

    cout << "Starting research...\n";
    cout << "Does PageRank favor virality over relevance,\n";
    cout << "and can weighted PageRank improve factual accuracy in search results?\n\n";

    // Regular PageRank
    pair<vector<double>, int> pageRankResult = PageRank(dg);
    cout << "Normal PageRank (iterations = " << pageRankResult.second << ")\n";
    printRanksSorted(pageRankResult.first, credibility);

    // Weighted PageRank
    pair<vector<double>, int> pageRankWeightedResult = PageRankWeighted(dg, credibility);
    cout << "Weighted PageRank (iterations = " << pageRankWeightedResult.second << ")\n";
    printRanksSorted(pageRankWeightedResult.first, credibility);

    return 0;
}

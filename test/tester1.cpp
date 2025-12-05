#define CATCH_CONFIG_MAIN // Tells Catch2 to provide a main() function
#include "alg_graphs.h"
#include <catch2/catch_all.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <utility>
#include <algorithm>

using namespace std;
using Catch::Approx;

// Credibility levels for different types of web pages (from 0 to 1 since probability)
struct Credibility
{
	double score;
	string label;
};

const Credibility GOVERNMENT = {1.0, "Government"}; // official government sites (.gov)
const Credibility ACADEMIC = {0.9, "Academic"};		// university, peer-reviewed papers (.edu)
const Credibility COMMERCIAL = {0.7, "Commercial"}; // major company websites (.com)
const Credibility PUBLIC = {0.5, "Public"};			// news, general public information (.org, .net)
const Credibility PERSONAL = {0.3, "Personal"};		// personal blogs or unknown authors
const Credibility SCAM = {0.1, "Scam"};				// spam, fake, or untrusted sources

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

TEST_CASE("PageRank Equal Nodes", "[tag1]")
{
	// Symmetric 4-node cycle
	Digraph dg(4);
	dg.add_edge(0, 1);
	dg.add_edge(1, 2);
	dg.add_edge(2, 3);
	dg.add_edge(3, 0);

	pair<vector<double>, int> result = PageRank(dg, 0.85, 100);

	const vector<double> &pr = result.first;
	int iterations = result.second;

	// Should be equal since symmetric cycle
	CHECK(pr[0] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[1] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[2] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[3] == Approx(1.0 / 4.0).epsilon(0.01));

	// Ensure we converged within the max iterations
	CHECK(iterations <= 100);
}

TEST_CASE("PageRank Sink Nodes", "[tag2]")
{

	// No edges
	Digraph dg(4);

	pair<vector<double>, int> result = PageRank(dg, 0.85, 100);

	const vector<double> &pr = result.first;
	int iterations = result.second;

	// Should be equal since no edges, can equally teleport anywhere
	CHECK(pr[0] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[1] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[2] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[3] == Approx(1.0 / 4.0).epsilon(0.01));

	// Ensure we converged within the max iterations
	CHECK(iterations <= 100);
}

TEST_CASE("PageRank Viral Nodes", "[tag3]")
{

	// D and C are viral nodes (D higher since endorsed by C too), followed by A, then B
	Digraph dg(4);
	dg.add_edge(0, 2);
	dg.add_edge(1, 2);
	dg.add_edge(1, 3);
	dg.add_edge(2, 3);
	dg.add_edge(3, 0);

	auto result = PageRank(dg, 0.85, 100);
	const vector<double> pr = result.first;
	const int iterations = result.second;

	// Should be D, C, A, B
	CHECK(pr[3] > pr[2]);
	CHECK(pr[2] > pr[0]);
	CHECK(pr[0] > pr[1]);

	// Ensure we converged within the max iterations
	CHECK(iterations <= 100);
}

TEST_CASE("PageRankWeighted Equal Nodes", "[tag4]")
{
	// Symmetric 4-node cycle
	Digraph dg(4);
	dg.add_edge(0, 1);
	dg.add_edge(1, 2);
	dg.add_edge(2, 3);
	dg.add_edge(3, 0);

	// Symmetric 3-node cycle with different credibility
	vector<Credibility> cred = {ACADEMIC, PUBLIC, GOVERNMENT, PERSONAL};

	auto result = PageRankWeighted(dg, cred);

	const vector<double> pr = result.first;
	const int iterations = result.second;

	// Should be Government (C), Academic (A), Public (B), Personal (D)
	CHECK(pr[2] > pr[0]);
	CHECK(pr[0] > pr[1]);
	CHECK(pr[1] > pr[3]);

	// Ensure we converged within the max iterations
	CHECK(iterations <= 100);
}

TEST_CASE("PageRankWeighted Sink Nodes", "[tag5]")
{
	// No edges
	Digraph dg(4);

	// Symmetric 4-node graph with different credibility
	vector<Credibility> cred = {ACADEMIC, PUBLIC, GOVERNMENT, PERSONAL};

	pair<vector<double>, int> result = PageRankWeighted(dg, cred);

	const vector<double> &pr = result.first;
	int iterations = result.second;

	// Should be equal since no edges, can equally teleport anywhere
	CHECK(pr[0] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[1] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[2] == Approx(1.0 / 4.0).epsilon(0.01));
	CHECK(pr[3] == Approx(1.0 / 4.0).epsilon(0.01));

	// Ensure we converged within the max iterations
	CHECK(iterations <= 100);
}

TEST_CASE("PageRankWeighted Viral Nodes", "[tag6]")
{

	// D and C are viral nodes (C higher since Government), followed by A, then B
	Digraph dg(4);
	dg.add_edge(0, 2);
	dg.add_edge(1, 2);
	dg.add_edge(1, 3);
	dg.add_edge(2, 3);
	dg.add_edge(3, 0);

	vector<Credibility> cred = {ACADEMIC, PUBLIC, GOVERNMENT, PERSONAL};

	auto result = PageRankWeighted(dg, cred);
	const vector<double> pr = result.first;
	const int iterations = result.second;

	// Should be Government (C), Academic (A), Personal (D), Public (B)
	CHECK(pr[2] > pr[0]);
	CHECK(pr[0] > pr[3]);
	CHECK(pr[3] > pr[1]);

	// Ensure we converged within the max iterations
	CHECK(iterations <= 100);
}

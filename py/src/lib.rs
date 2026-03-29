use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use std::collections::HashMap;
use ::trueno_graph::{
    CsrGraph as RustCsrGraph, NodeId,
    bfs, find_callers, pagerank, dijkstra, dijkstra_path,
    louvain, connected_components, kosaraju_scc,
    is_cyclic, toposort,
    find_patterns, Pattern,
};

/// Python wrapper around trueno-graph's CsrGraph.
#[pyclass]
struct Graph {
    inner: RustCsrGraph,
}

#[pymethods]
impl Graph {
    /// Create an empty graph.
    #[new]
    fn new() -> Self {
        Graph {
            inner: RustCsrGraph::new(),
        }
    }

    /// Build a graph from a list of (source, target, weight) tuples.
    #[staticmethod]
    fn from_edges(edges: Vec<(u32, u32, f32)>) -> PyResult<Self> {
        let edge_list: Vec<(NodeId, NodeId, f32)> = edges
            .into_iter()
            .map(|(s, t, w)| (NodeId(s), NodeId(t), w))
            .collect();
        let inner = RustCsrGraph::from_edge_list(&edge_list)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Graph { inner })
    }

    /// Add an edge to the graph.
    fn add_edge(&mut self, src: u32, dst: u32, weight: f32) -> PyResult<()> {
        self.inner
            .add_edge(NodeId(src), NodeId(dst), weight)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Set a human-readable name for a node.
    fn set_node_name(&mut self, node: u32, name: String) {
        self.inner.set_node_name(NodeId(node), name);
    }

    /// Get the name of a node, if set.
    fn get_node_name(&self, node: u32) -> Option<String> {
        self.inner.get_node_name(NodeId(node)).map(|s| s.to_string())
    }

    /// Number of nodes in the graph.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    /// Number of edges in the graph.
    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    /// Get outgoing neighbor node IDs.
    fn outgoing_neighbors(&self, node: u32) -> PyResult<Vec<u32>> {
        self.inner
            .outgoing_neighbors(NodeId(node))
            .map(|s| s.to_vec())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Get incoming neighbor node IDs.
    fn incoming_neighbors(&self, node: u32) -> PyResult<Vec<u32>> {
        self.inner
            .incoming_neighbors(NodeId(node))
            .map(|s| s.to_vec())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// BFS traversal from source. Returns list of reachable node IDs.
    fn bfs(&self, source: u32) -> PyResult<Vec<u32>> {
        bfs(&self.inner, NodeId(source))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Find all callers of a target node up to max_depth.
    fn find_callers(&self, target: u32, max_depth: usize) -> PyResult<Vec<u32>> {
        find_callers(&self.inner, NodeId(target), max_depth)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Compute PageRank scores. Returns list of scores indexed by node ID.
    fn pagerank(&self, max_iterations: usize, tolerance: f32) -> PyResult<Vec<f32>> {
        pagerank(&self.inner, max_iterations, tolerance)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Dijkstra shortest paths from source. Returns dict {node_id: distance}.
    fn dijkstra(&self, source: u32) -> HashMap<u32, f32> {
        dijkstra(&self.inner, NodeId(source))
            .into_iter()
            .map(|(k, v)| (k.0, v))
            .collect()
    }

    /// Shortest path between two nodes. Returns (distance, [node_ids]) or None.
    fn shortest_path(&self, source: u32, target: u32) -> Option<(f32, Vec<u32>)> {
        dijkstra_path(&self.inner, NodeId(source), NodeId(target))
            .map(|(dist, path)| (dist, path.into_iter().map(|n| n.0).collect()))
    }

    /// Louvain community detection. Returns dict with 'communities', 'modularity', 'num_communities'.
    fn louvain(&self) -> PyResult<PyObject> {
        let result = louvain(&self.inner)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Python::with_gil(|py| {
            let dict = pyo3::types::PyDict::new(py);
            let communities: Vec<Vec<u32>> = result
                .communities
                .iter()
                .map(|c| c.iter().map(|n| n.0).collect())
                .collect();
            dict.set_item("communities", communities)?;
            dict.set_item("modularity", result.modularity)?;
            dict.set_item("num_communities", result.num_communities)?;
            Ok(dict.into())
        })
    }

    /// Number of connected components.
    fn connected_components(&self) -> usize {
        connected_components(&self.inner)
    }

    /// Strongly connected components. Returns list of lists of node IDs.
    fn strongly_connected_components(&self) -> Vec<Vec<u32>> {
        kosaraju_scc(&self.inner)
            .into_iter()
            .map(|c| c.into_iter().map(|n| n.0).collect())
            .collect()
    }

    /// Check if the graph contains a cycle.
    fn is_cyclic(&self) -> bool {
        is_cyclic(&self.inner)
    }

    /// Topological sort. Returns ordered list of node IDs or error if cyclic.
    fn toposort(&self) -> PyResult<Vec<u32>> {
        toposort(&self.inner)
            .map(|v| v.into_iter().map(|n| n.0).collect())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Detect god class anti-pattern (nodes with fan-out >= threshold).
    fn find_god_classes(&self, min_callees: usize) -> PyResult<Vec<HashMap<String, PyObject>>> {
        let pattern = Pattern::god_class(min_callees);
        let matches = find_patterns(&self.inner, &pattern)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Python::with_gil(|py| {
            Ok(matches
                .into_iter()
                .map(|m| {
                    let mut d = HashMap::new();
                    d.insert("pattern".to_string(), m.pattern_name.into_pyobject(py).unwrap().into_any().unbind());
                    d.insert("severity".to_string(), format!("{:?}", m.severity).into_pyobject(py).unwrap().into_any().unbind());
                    let nodes: HashMap<u32, u32> = m.node_mapping.into_iter().map(|(k, v)| (k, v.0)).collect();
                    d.insert("nodes".to_string(), nodes.into_pyobject(py).unwrap().into_any().unbind());
                    d
                })
                .collect())
        })
    }

    /// Detect circular dependencies.
    fn find_circular_deps(&self, cycle_length: usize) -> PyResult<Vec<HashMap<String, PyObject>>> {
        let pattern = Pattern::circular_dependency(cycle_length);
        let matches = find_patterns(&self.inner, &pattern)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Python::with_gil(|py| {
            Ok(matches
                .into_iter()
                .map(|m| {
                    let mut d = HashMap::new();
                    d.insert("pattern".to_string(), m.pattern_name.into_pyobject(py).unwrap().into_any().unbind());
                    d.insert("severity".to_string(), format!("{:?}", m.severity).into_pyobject(py).unwrap().into_any().unbind());
                    let nodes: HashMap<u32, u32> = m.node_mapping.into_iter().map(|(k, v)| (k, v.0)).collect();
                    d.insert("nodes".to_string(), nodes.into_pyobject(py).unwrap().into_any().unbind());
                    d
                })
                .collect())
        })
    }

    /// Detect dead code (nodes with no incoming edges).
    fn find_dead_code(&self) -> PyResult<Vec<HashMap<String, PyObject>>> {
        let pattern = Pattern::dead_code();
        let matches = find_patterns(&self.inner, &pattern)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Python::with_gil(|py| {
            Ok(matches
                .into_iter()
                .map(|m| {
                    let mut d = HashMap::new();
                    d.insert("pattern".to_string(), m.pattern_name.into_pyobject(py).unwrap().into_any().unbind());
                    d.insert("severity".to_string(), format!("{:?}", m.severity).into_pyobject(py).unwrap().into_any().unbind());
                    let nodes: HashMap<u32, u32> = m.node_mapping.into_iter().map(|(k, v)| (k, v.0)).collect();
                    d.insert("nodes".to_string(), nodes.into_pyobject(py).unwrap().into_any().unbind());
                    d
                })
                .collect())
        })
    }

    fn __repr__(&self) -> String {
        format!("Graph(nodes={}, edges={})", self.inner.num_nodes(), self.inner.num_edges())
    }
}

/// trueno-graph: GPU-first embedded graph database for code analysis.
#[pymodule]
fn trueno_graph(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Graph>()?;
    Ok(())
}

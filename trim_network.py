"""
1. Rebuild from OSM
2. Compute 2-hop subgraph of junction 1057091546
3. Remove unwanted edges/junctions directly in XML
4. Add TLS at 1057091546
"""
import subprocess
import xml.etree.ElementTree as ET

NET = "thimphu.net.xml"
OSM = "thimphu.osm"
TARGET = "1057091546"
HOPS = 2

# ── Step 1: Rebuild from OSM ────────────────────────────────────────────────
print("=== Step 1: netconvert from OSM ===")
r = subprocess.run([
    "netconvert",
    "--osm-files", OSM,
    "-o", NET,
    "--geometry.remove",
    "--roundabouts.guess",
    "--ramps.guess",
    "--junctions.join",
    "--remove-edges.by-vclass", "pedestrian,bicycle",
    "--keep-edges.by-vclass", "passenger",
], capture_output=True, text=True)
print("rc:", r.returncode, r.stderr[:200] if r.stderr else "")

# ── Step 2: BFS to find 2-hop subgraph ─────────────────────────────────────
print(f"\n=== Step 2: 2-hop BFS from {TARGET} ===")
tree = ET.parse(NET)
root = tree.getroot()

edges = {}
for e in root.findall("edge"):
    if e.get("function") == "internal":
        continue
    eid, efrom, eto = e.get("id"), e.get("from"), e.get("to")
    if eid and efrom and eto:
        edges[eid] = (efrom, eto)

j_edges = {}
for eid, (efrom, eto) in edges.items():
    j_edges.setdefault(efrom, set()).add(eid)
    j_edges.setdefault(eto, set()).add(eid)

visited = {TARGET}
frontier = {TARGET}
keep_edges = set()

for _ in range(HOPS):
    nf = set()
    for jid in frontier:
        for eid in j_edges.get(jid, set()):
            keep_edges.add(eid)
            for nbr in edges[eid]:
                if nbr not in visited:
                    visited.add(nbr)
                    nf.add(nbr)
    frontier = nf

keep_junctions = visited
remove_edges = set(edges.keys()) - keep_edges

print(f"Keep junctions ({len(keep_junctions)}): {sorted(keep_junctions)}")
print(f"Keep edges     ({len(keep_edges)}): {sorted(keep_edges)}")
print(f"Remove edges   ({len(remove_edges)}): {sorted(remove_edges)}")

# ── Step 3: XML trim ────────────────────────────────────────────────────────
print("\n=== Step 3: XML trim ===")

# Remove unwanted plain edges (non-internal)
for e in root.findall("edge"):
    if e.get("function") == "internal":
        continue
    if e.get("id") in remove_edges:
        root.remove(e)

# Remove unwanted non-internal junctions
for j in root.findall("junction"):
    jid = j.get("id")
    if jid and not jid.startswith(":") and jid not in keep_junctions:
        root.remove(j)

# Remove internal edges/junctions whose parent junction is removed
# (they have ids like ":junctionid_N")
for e in root.findall("edge"):
    if e.get("function") == "internal":
        parent = e.get("id", "").lstrip(":").split("_")[0]
        # rebuild parent id from internal edge id format :JUNCID_N_M
        parts = e.get("id", "").lstrip(":").rsplit("_", 2)
        # id format: :JUNCID_linkIndex_laneIndex  — junction is everything before last two _
        junc_id = "_".join(parts[:-2]) if len(parts) > 2 else parts[0]
        if junc_id not in keep_junctions:
            root.remove(e)

for j in root.findall("junction"):
    if j.get("id", "").startswith(":"):
        inner = j.get("id", "").lstrip(":")
        parts = inner.rsplit("_", 2)
        junc_id = "_".join(parts[:-2]) if len(parts) > 2 else parts[0]
        if junc_id not in keep_junctions:
            root.remove(j)

# Remove roundabouts that reference any removed edge
for rb in root.findall("roundabout"):
    rb_edges = set(rb.get("edges", "").split())
    if rb_edges & remove_edges:
        root.remove(rb)

# Remove connections referencing removed edges
for c in root.findall("connection"):
    if c.get("from") in remove_edges or c.get("to") in remove_edges:
        root.remove(c)

# Remove tlLogic blocks for removed junctions
for tl in root.findall("tlLogic"):
    if tl.get("id") not in keep_junctions:
        root.remove(tl)

ET.indent(tree, space="    ")
tree.write(NET, encoding="unicode", xml_declaration=True)
print("XML trim done.")

# ── Step 4: Add TLS via netconvert ─────────────────────────────────────────
print(f"\n=== Step 4: Add TLS at {TARGET} ===")
r = subprocess.run([
    "netconvert",
    "--sumo-net-file", NET,
    "-o", NET,
    "--tls.set", TARGET,
    "--no-turnarounds",
], capture_output=True, text=True)
print("rc:", r.returncode, r.stderr[:300] if r.stderr else "OK")

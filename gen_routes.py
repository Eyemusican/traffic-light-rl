import random, collections
random.seed(42)

routes = [
    ("r1", "south_to_center center_to_north"),
    ("r2", "south_to_center center_to_west"),
    ("r3", "south_to_center center_to_east"),
    ("r4", "west_to_center center_to_north"),
    ("r5", "west_to_center center_to_east"),
]

lines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    "<routes>",
    '    <vType id="car"        guiShape="passenger"  color="0,100,255"/>',
    '    <vType id="bus"        guiShape="bus"        color="255,150,0"/>',
    '    <vType id="motorcycle" guiShape="motorcycle" color="255,0,0"/>',
    "",
]
for rid, edges in routes:
    lines.append(f'    <route id="{rid}" edges="{edges}"/>')
lines.append("")

random.seed(42)
for i in range(500):
    rid, _ = random.choice(routes)
    lines.append(f'    <vehicle type="car" id="v{i}" route="{rid}" depart="{i*2:.2f}"/>')

lines.append("</routes>")

with open("thimphu_new.rou.xml", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

random.seed(42)
ct = collections.Counter(random.choice(routes)[0] for _ in range(500))
print("Vehicles per route:")
for k, v in sorted(ct.items()):
    print(f"  {k}: {v}")

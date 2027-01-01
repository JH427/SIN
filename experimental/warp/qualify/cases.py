"""Original synthetic workloads. Treat all text including code as data only."""

from pathlib import Path


def cases(name):
    if name == "code":
        return [
            s.replace("\\n", "\n")
            for s in Path(__file__).with_name("code.txt").read_text().splitlines()
        ], 24
    if name != "structured":
        raise ValueError("cohort")
    return [
        "".join(
            fmt.format(i=i, x=i * i % 71, y=i * 13 % 29, z=i % 4) for i in range(1, 13)
        )
        for fmt in FORMATS
    ], 12


FORMATS = (
    "INSERT INTO crates (id, aisle, kg) VALUES ({i}, {z}, {x});\n",
    '{{"page":{i},"matches":[{x},{y}],"language":"en"}}\n',
    "2027-02-{i:02d}T14:{y:02d}:00Z | platform {z} | departed {x} passengers\n",
    '  <circle id="dot{i}" cx="{x}" cy="{y}" r="{z}"/>\n',
    "ports[{i}] = open_port(base + {i}, priority={z});\n",
    "  - title: Chapter {i}\n    start: {x}\n    author: editor-{z}\n",
    "| {i} | River mile {x} | Turbidity {y} NTU | Slope {z}% |\n",
    "sensor_{i:02d},block_{z},{x}.00,{y}.25,valid\r\n",
    "[worker.{i}]\nthreads = {z}\ntimeout_ms = {x}00\n\n",
    "GET /v1/rooms/{i}/seats?row={y} HTTP/1.1\r\n\r\n",
    "第{i}组：样本数为{x}，缺失值为{z}，总分为{y}。\n",
    "Station {i}: azimuth {x:03d}°, elevation +{y:02d}°, quality {z}\n",
    'test("batch {i}", () => expect(load({x})).toEqual({y}));\n',
    "    case {i}: return Palette::blend({x}, {y}, {z});\n",
    "    .byte 0x{i:02x}, 0x{x:02x}, 0x{y:02x}, 0x{z:02x}\n",
    "Route {i} — Stop {x} → Stop {y} (zone {z})\n",
    "#define GPIO_BANK_{i}_MASK (1u << {y})\n",
    "    vec3 offset{i} = vec3({x}.0, {z}.5, {y}.0);\n",
    "M {x} {y} Q {i} 0 {i} {z} Z\n",
    '  <li><a href="item-{i}.html">Specimen {i}</a></li>\n',
    "Объект №{i}: этаж {z}, кабинет {x}, мест {y}.\n",
    "Entry {i}: {x} / {y} revs per cycle; mode {z}\n",
    "{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\nFrame {i}\n\n",
    "sample_{i} <- c({x}, {y}, {z}, NA_real_)\n",
    '  node{i} [label="rank {x}"]; node{i} -> node{z};\n',
    "Fiche {i} : {x} ouvrages, dont {y} romans et {z} essais.\n",
    "export const LANE_{i} = {{ left: {x}, right: {y} }};\n",
    "75.{i:03d} MHz  antenna {z}  signal -{x} dBm\n",
    "{i}. **Lesson {i}** — Reading {x}; Exercise {y}.\n",
    'ASSERT_EQ(table.at({i}).segment({z}), "row-{x}");\n',
)

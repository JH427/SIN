"""Fixed study: distinct affine templates, not representative natural workloads."""

import sys

FORMS = (
    "const port{i} = base + {i};\n",
    '<tile id="t{i}" x="{a}" y="8" />\n',
    "  - name: worker-{p}\n    port: {h}\n",
    "#{i}: light {i} is on.\n",
    "assert_equal(index[{i}], {a});\n",
    "    case {i}: return run_step_{i}();\n",
    "zone-{p} IN A 192.0.2.{i}\n",
    "channel {p} gain 0.5 muted false\n",
    "| Week {i} | Lesson {b} | Review {b} |\n",
    "lot={p};origin=north;status=waiting\n",
    "LOAD R{i}, [base+{a}]\n",
    '{{"seq":{i},"prev":{prev},"next":{nxt}}}\n',
    "CREATE TABLE shelf_{i} (value INTEGER);\n",
    "    sample_{p} = readings[{prev}:{i}]\n",
    "CHAPTER {i} .......... {b}\n",
    "第{i}行：数据编号{p}，状态正常。\n",
    "2028-03-{p} 08:00  Sunrise service\n",
    "Point({i}, {i}) -> Point({nxt}, {nxt})\n",
    "Etappe {i}: von Station {i} bis Station {nxt}.\n",
    "#define SENSOR_{i} (1u << {i})\n",
    "Row {i}: seat A, seat B, seat C, seat D\n",
    "    output[{b}] = input[{i}];\n",
    "Route {p} — quai {i} — direct\n",
    "    fn col_{i}(&self) -> i32;\n",
    "set_property PIN_{i} IO_{p}\n",
    "00:00:{p},000 --> 00:00:{p},500\n{i}\n\n",
    '  "id-{i}": "group-{i}",\n',
    "frame {i} starts at byte {a}\n",
    "Device {p}: ready\r\n",
    "  li:nth-child({i}) {{ order: {b}; }}\n",
)


def requests():
    return {
        str(j): (
            "".join(
                fmt.format(
                    i=i,
                    p=f"{i:02d}",
                    a=i * 8,
                    b=i * 2,
                    prev=i - 1,
                    nxt=i + 1,
                    h=7000 + i,
                )
                for i in range(1, 10)
            ),
            96,
        )
        for j, fmt in enumerate(FORMS)
    }


if __name__ == "__main__":
    from .__main__ import evaluate

    evaluate(sys.argv[1], requests(), 6)

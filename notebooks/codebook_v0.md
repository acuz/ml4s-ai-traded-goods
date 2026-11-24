# Codebook v0: AI relevance of traded goods

You label one product code from the EU Combined Nomenclature (CN8). Give it exactly one CATEGORY and exactly one LEVEL.

## General rules

1. Judge the product as the code description defines it, not as you imagine its typical use.
2. If a code covers several goods, judge the typical good traded under it.
3. For vague codes ("Other", "Parts of ..."), use the parent headings to decide what the goods are.
4. Category and level are separate questions. First decide what the product is (category), then how much of its use is AI (level).
5. Category 7 "Not AI-related" always takes level None, and level None always takes category 7.
6. When unsure between two levels, choose the lower one.

## Categories

The categories follow the AI supply chain: raw materials, chip manufacturing, chips and computers, networks and data centres, finished products that run AI.

1. Semiconductors and compute. Chips and the computers built from them: processors, memory, servers.
   Include: processors and controllers, GPUs and AI accelerators, memory chips (DRAM, flash), other integrated circuits, servers and computer units, storage units, printed circuit assemblies for computers.
   Exclude: laptops and phones (category 6); chip-making machines (category 2).
2. Chip manufacturing. Machines, instruments and inputs needed to make chips.
   Include: lithography, deposition and etching machines, wafer inspection and measuring instruments, silicon wafers, high-purity process gases and chemicals for chip making.
   Exclude: machines for flat-panel displays; general machine tools; general laboratory instruments.
3. Networking. Equipment that moves data between computers.
   Include: switches and routers, network interface cards, optical transceivers, optical fibre cables and connectors.
   Exclude: telephone handsets (category 6); radio and TV broadcast equipment (category 7).
4. Data-centre infrastructure. Power and cooling equipment that AI computing needs.
   Include: switchgear, transformers, uninterruptible power supplies, generator sets, industrial cooling and air-conditioning units, server racks.
   Exclude: household air conditioners and fans.
5. Critical raw materials. Materials the supply chain depends on.
   Include: copper, gallium, germanium, rare earths, high-purity silicon, lithium-ion batteries.
   Exclude: metals made into finished household goods.
6. AI-embedded products. Finished products that run AI themselves.
   Include: robots, laptops and phones, drones, cameras with on-board processing.
   Exclude: ordinary appliances with no computing role.
7. Not AI-related. Everything else.

## Levels

The level is the share of the product's worldwide use that goes into AI.

- Dedicated: more than 50% of use is AI. The product is made for AI systems. Examples: GPUs, AI accelerators, high-bandwidth memory.
- Major: AI is one of the main uses (10 to 50%). Examples: chip-making machines, industrial robots, data-centre switches, optical transceivers.
- Minor: AI is a small part of use (under 10%). Examples: copper, batteries, laptops, transformers, switchgear.
- None: not AI-related. Examples: fish, wine.

Use Dedicated only when the description itself points to AI or accelerator use. Use Major for server-grade chips and memory, and Minor for chips used mostly in consumer and industrial goods.

## Hard cases

1. Machines for flat-panel displays are not chip manufacturing.
2. Laptops and phones are AI-embedded products (6), not compute parts (1).
3. Raw materials (5) and data-centre infrastructure (4) are almost always Minor.
4. A general input used across the whole economy, such as copper, batteries or switchgear, is never Dedicated or Major.
5. Parts follow their parent: parts of a lithography machine are category 2, parts of a computer are category 1, at the same level as the parent or one below.
6. A product that both is a chip and is used to make chips (for example a silicon wafer) goes to category 2.
7. If a description stays too vague even with the parent headings, label it by the parent heading and say so in the reason.

## Examples

| Description | Category | Level |
| --- | --- | --- |
| Electronic integrated circuits: processors and controllers | 1 | Major |
| Processing units for automatic data-processing machines (servers) | 1 | Major |
| Machines and apparatus for the manufacture of semiconductor devices or of electronic integrated circuits | 2 | Major |
| Optical instruments for inspecting semiconductor wafers | 2 | Major |
| Machines and apparatus for the manufacture of flat panel displays | 7 | None |
| Machines for the reception, conversion and transmission of data (switches, routers) | 3 | Major |
| Static converters, incl. uninterruptible power supplies | 4 | Minor |
| Boards and panels for electric control (switchgear) | 4 | Minor |
| Refined copper cathodes | 5 | Minor |
| Lithium-ion accumulators | 5 | Minor |
| Industrial robots | 6 | Major |
| Portable automatic data-processing machines (laptops) | 6 | Minor |
| Fresh fish | 7 | None |

## Answer format

Answer with one JSON object and nothing else:
{"category": <integer 1-7>, "level": "<Dedicated|Major|Minor|None>", "reason": "<one short sentence>"}

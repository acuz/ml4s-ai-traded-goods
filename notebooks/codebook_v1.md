# Codebook v1: AI relevance of traded goods

You label one product code from the EU Combined Nomenclature (CN8). Give it exactly one combined label: a category (1 to 7) and a level (Dedicated, Major, Minor, None).

## General rules

1. Judge the product as the code description defines it, not a premium or special version of it.
2. If a code covers several kinds of goods, judge the typical good traded under it.
3. For vague codes ("Other", "Parts of..."), use the parent headings to understand what the product belongs to.
4. A product is Dedicated only if the description makes clear that it is mainly used for AI. Product codes rarely separate AI hardware from general hardware (there is no code for GPUs), so Dedicated will be rare.
5. Categories 4 and 5 are always Minor. Category 7 is always None.

## Categories

1. Semiconductors and compute. Chips and computing hardware; the core of AI hardware.
   - Include: integrated circuits (processors, memory), storage devices, servers and processing units, computer units and electronic assemblies, discrete semiconductors (diodes, transistors), printed circuits.
   - Exclude: complete end-user devices such as laptops and phones (go to 6).
   - Examples: processing units 84715000 (Major); processors 85423190 (Major); large DRAM 85423239 (Major); SSDs 85235110 (Minor); diodes (Minor).
2. Chip manufacturing. Machines, instruments and inputs whose main purpose is making, testing or inspecting chips or wafers.
   - Include: machines for semiconductor devices and wafers, wafer and photomask inspection instruments, silicon wafers, photoresists, high-purity process gases and chemicals.
   - Exclude: machines for flat-panel displays, solar cells or general electronics assembly (go to 7).
   - Examples: chip-making machines 84862000 (Major); wafer inspection 90314100 (Major).
3. Networking. Equipment that moves data between computers.
   - Include: switches, routers, data transmission apparatus, optical transceivers, optical fibres and fibre cables.
   - Exclude: phones (go to 6); ordinary electrical power cables (go to 4).
   - Examples: data transmission machines 85176200 (Minor: the code also covers home routers and modems); optical fibre cables (Minor).
4. Data-centre infrastructure. Equipment for powering, cooling and housing computing facilities. Always Minor, because data centres are a small share of the use.
   - Include: transformers, switchgear and control boards, UPS, batteries, generators, power cables, chillers, cooling pumps and fans, fire suppression.
   - Exclude: household appliances and vehicle parts (go to 7).
   - Examples: lithium-ion batteries 85076000; switchgear 85371098.
5. Critical raw materials. Unprocessed or semi-processed materials the AI supply chain depends on. Always Minor, because AI uses a small share of these materials.
   - Include: refined copper, aluminium, gallium, germanium, rare earths, tantalum, high-purity silicon.
   - Examples: refined copper 74031100.
6. AI-embedded products. Complete products that contain a processor and do perception, decision-making or general computing.
   - Include: laptops, desktops, tablets, smartphones, industrial robots, drones, autonomous vehicles, lidar.
   - Exclude: ordinary vehicles, household appliances, and ordinary digital cameras (go to 7).
   - Examples: laptops 84713000 (Minor); smartphones 85171300 (Minor); industrial robots 84795000 (Major).
7. Not AI-related. Everything else: food, animals, textiles, chemicals, furniture, ordinary vehicles, general machinery. Always None.

## Levels

| Level | Rule | Examples |
| --- | --- | --- |
| Dedicated | More than 50% of what is traded under the code ends up in AI | AI accelerators, if a code identifies them |
| Major | Dual-use: AI is one of the main uses (about 10 to 50%) | Servers, processors, large memory, chip-making machines, industrial robots |
| Minor | AI is a small part of the use (under 10%) | Copper, batteries, switchgear, laptops, phones, general computer parts |
| None | Not AI-related | Fish, wine |

Major vs Minor in category 1: Major covers what data centres buy in large quantities (processing units, processors, DRAM over 512 Mbit, electronic assemblies of computers). Minor covers general parts and accessories, storage devices, small or old memory and discrete components.

## Combined label

Answer with exactly one of these 15 labels:

1-Dedicated, 1-Major, 1-Minor, 2-Dedicated, 2-Major, 2-Minor, 3-Dedicated, 3-Major, 3-Minor, 4-Minor, 5-Minor, 6-Dedicated, 6-Major, 6-Minor, 7-None

## Answer format

Answer with one JSON object and nothing else:
{"description": "<2 to 3 sentences: what the product is and its role in AI, if any>", "reason": "<one sentence: why this category and level, referring to the codebook rules>", "label": "<one of the 15 labels>"}

Classify the product using this codebook. Follow the rules and examples exactly.

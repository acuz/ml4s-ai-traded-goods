# Codebook v6: AI relevance of traded goods

You label one product code from the EU Combined Nomenclature (CN8). Give it exactly one combined label: a category (1 to 7) and a level (Dedicated, Major, Minor, None).

The level describes the product's role in AI hardware, judged by the value of what is traded under the code in 2025 to 2026. It is a qualitative judgement, not an estimate of a share or percentage.

## General rules

1. The description and parent headings define which goods fall under the code. The level depends on what those goods are mostly used for, judged by trade value in 2025 to 2026.
2. If a code covers several kinds of goods, judge the goods that make up most of the value traded under it.
3. For vague codes ("Other", "Parts of..."), use the parent headings to understand what the product belongs to.
4. Product codes do not name AI hardware (there is no code for GPUs), so Dedicated depends on your knowledge of whether hardware built for AI most likely makes up most of the value traded under a generic code. Exact figures do not exist and are not required: judge what is most likely, and name the AI or data-centre product in the reason. That AI is a growing or important use is not enough on its own; that is Major.
5. Categories 4 and 5 are always Minor. Category 7 is always None. Dedicated is only possible in categories 1 and 3.
6. The include lists of categories 1 to 6 are closed. A product belongs to one of these categories only if it is one of the listed kinds of goods, or a part that the description or parent headings limit to those goods. Every other product goes to category 7 (None), even if some of it may end up in AI hardware, chip factories or data centres. Do not use your own knowledge of where a general product might be used to move it out of category 7.

## Categories

1. Semiconductors and compute. Chips and computing hardware; the core of AI hardware.
   - Include: integrated circuits (processors, memory), storage devices and data storage media for computers, servers and processing units, computer units and electronic assemblies, discrete semiconductors (diodes, transistors), printed circuits.
   - Exclude: complete end-user devices such as laptops and phones (go to 6); passive components such as capacitors, resistors and inductors, which are general electronics (go to 7); media for recording sound or video and other residual recording media (go to 7).
   - Examples: processing units, computer systems (which include servers), processors, large DRAM, multichip memories and electronic assemblies of computers are Dedicated or Major, depending on decision rule 2; SSDs 85235110 (Minor); flash memory (Minor); diodes and transistors (Minor); capacitors and resistors (None, category 7).
2. Chip manufacturing. Machines, instruments and inputs whose main purpose is making, testing or inspecting chips or wafers.
   - Include: machines for semiconductor devices and wafers, wafer and photomask inspection instruments, silicon wafers, photoresists, high-purity process gases and chemicals.
   - Exclude: machines for flat-panel displays, solar cells or general electronics assembly (go to 7); machines for making optical fibres or other networking goods (go to 7).
   - Level: goods made only for semiconductor production are Major, including parts of chip-making machines and instruments, doped silicon wafers for electronics, and fittings made for semiconductor furnaces. Do not lower the level because chips also serve non-AI uses: AI chips cannot be made without them. Inputs that the description does not limit to semiconductors (general gases, chemicals, plastics, quartz glass n.e.s.) are not chip-manufacturing goods: they go to category 7 (None).
   - Examples: chip-making machines 84862000 (Major); wafer inspection 90314100 (Major); doped silicon wafers for electronics 38180019 (Major); quartz reactor tubes for semiconductor furnaces 70200005 (Major); fluorinated gases or plastic boxes not limited to semiconductors (None, category 7).
3. Networking. Equipment that moves data between computers.
   - Include: switches, routers, data transmission apparatus, optical transceivers, optical fibres and fibre cables, and cables that the description identifies as data or telecommunication cables (for example coaxial cable).
   - Exclude: phones (go to 6); ordinary insulated electric conductors and power cables, whatever their voltage, unless the description identifies them as data or telecommunication cables (go to 4).
   - Examples: data transmission machines 85176200 (Minor: the code also covers home routers and modems); optical fibre cables (Minor).
4. Data-centre infrastructure. Equipment for powering, cooling and housing computing facilities. Always Minor: these goods support AI facilities but are general-purpose and serve many other users.
   - Include: transformers, switchgear and control boards, UPS, batteries, generators, power cables and insulated electric conductors, chillers, cooling pumps and fans, fire suppression.
   - Exclude: household appliances and vehicle parts (go to 7); general electrical fittings, parts and accessories that are not themselves one of the listed kinds of equipment (go to 7).
   - Examples: lithium-ion batteries 85076000; switchgear 85371098; insulated electric conductors for a voltage up to 80 V 85444993.
5. Critical raw materials. Unprocessed or semi-processed materials the AI supply chain depends on. Always Minor: they are inputs far upstream of AI hardware and serve many other industries.
   - Include: refined copper, aluminium, gallium, germanium, rare earths, tantalum, high-purity silicon, in ores, unwrought, refined or powder form.
   - Exclude: semi-manufactures and articles made from these materials (bars, wire, sheets, foil, tubes, fittings) and scrap (go to 7).
   - Examples: refined copper 74031100.
6. AI-embedded products. Complete products that contain a processor and do perception, decision-making or general computing.
   - Include: laptops, desktops, tablets, smartphones, industrial robots, drones, autonomous vehicles, lidar.
   - Exclude: ordinary vehicles, household appliances, and ordinary digital cameras (go to 7).
   - Examples: laptops 84713000 (Minor); smartphones 85171300 (Minor); industrial robots 84795000 (Major).
7. Not AI-related. Everything else: food, animals, textiles, chemicals, furniture, ordinary vehicles, general machinery, and general electrical parts n.e.s. that are not limited to the goods of categories 1 to 6 (for example electrical parts of machinery n.e.s. 85480090). Always None.

## Levels

| Level | Role of the product | Examples |
| --- | --- | --- |
| Dedicated | Core: most of the value traded under the code is hardware built for AI or accelerated data-centre computing, even if the description is generic. | A code where most of the traded value is AI accelerator chips, GPU or accelerator boards, high-bandwidth memory or AI servers |
| Major | Key enabler: a general-purpose product that is a direct building block of AI computing or of making AI chips, and that AI and data centres rely on as one of its main uses. | Chip-making machines, wafer inspection, industrial robots; processors, processing units and large DRAM when decision rule 2 does not make them Dedicated |
| Minor | Peripheral: one of the kinds of goods listed in categories 1 to 6, used in AI systems, data centres or their supply chain but not specific to them. Products outside these lists are None, not Minor. | Copper, batteries, switchgear, laptops, phones, storage devices, general computer parts, discrete components |
| None | Not AI-related. | Fish, wine |

## Decision rules for the level

Apply these in order and stop at the first that fits.

1. If the product is not one of the kinds of goods listed in categories 1 to 6 (general rule 6), choose None (category 7).
2. If, in categories 1 or 3, hardware built for AI or accelerated data-centre computing (for example AI accelerator chips, GPU or accelerator boards, high-bandwidth memory, AI servers) most likely makes up most of the value traded under the code in 2025 to 2026, choose Dedicated, even if the description is generic and the code also covers other goods. The reason must name that AI product. If AI is a main use but most likely does not make up most of the value, go on to rule 3.
3. If the product itself does the computing, holds the working data of computers at scale, makes or inspects chips, or is a machine whose core function relies on AI (perception, autonomous control), and AI or data centres are among its main uses, choose Major.
4. Otherwise choose Minor: the product is general-purpose, supports the computing (power, cooling, housing, storage, accessories, parts), is a raw material, or is a consumer device where AI is one feature among many.
5. If two levels still seem possible, choose the level whose listed examples are closest to the product. Do not choose the lower level only because the product also has non-AI uses: almost every AI good does, and that is already what Major means. Between None and Minor, if in doubt, choose None.

Major vs Minor in category 1 applies only after decision rule 2 has ruled out Dedicated; it does not rule out Dedicated itself. Major covers the parts that do the computing or hold the working memory in data-centre machines (processing units, computer systems, processors, DRAM over 512 Mbit, multichip and multi-component memories, electronic assemblies of computers). Minor covers general parts and accessories, storage devices, flash memory, small or old memory and discrete components.

## Combined label

Answer with exactly one of these 13 labels:

1-Dedicated, 1-Major, 1-Minor, 2-Major, 2-Minor, 3-Dedicated, 3-Major, 3-Minor, 4-Minor, 5-Minor, 6-Major, 6-Minor, 7-None

## Answer format

Answer with one JSON object and nothing else:
{"description": "<2 to 3 sentences: what the product is and its role in AI, if any>", "reason": "<one sentence: why this category and level, referring to the codebook rules>", "label": "<one of the 13 labels>"}

Classify the product using this codebook. Follow the rules and examples exactly.

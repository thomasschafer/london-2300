# London 2300: design brief

A first-person video of someone walking through the City of London on a summer morning in 2300, rendered in
Blender. It should read as real footage someone filmed, not as a render or a sci-fi concept piece. This file is
the "what"; how it's built is up to the implementer.

## The bar

Someone scrolling past should think, for a second, that it's real footage. Two things make it fail:

1. **CG cleanliness:** perfect surfaces, empty streets, a camera gliding on rails, uniform lighting, no haze.
2. **Sci-fi cliché:** flying cars, holograms, neon and chrome. 2300 London is mostly an old city that has kept
   adapting. Change shows up in climate adaptation, materials, absent cars, and the skyline, not in spectacle.

## Where we walk

Start at Bank junction, on the pavement in front of the Bank of England's south front (Threadneedle Street side),
looking at its windowless Soane curtain wall. The real geography should be right, so build the street layout from
real footprints (OpenStreetMap is fine) and model the landmarks in detail:

- **Bank of England:** Soane's single-storey, windowless curtain wall with Corinthian columns, the Tivoli corner at
  Princes Street/Lothbury, and Baker's taller 1920s-30s block rising behind it.
- **Royal Exchange:** to the east, across Threadneedle Street. A Corinthian portico (eight columns) with a sculpted
  pediment and the inscription "THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF". In front of it are the Wellington
  equestrian statue and the war memorial.
- **Mansion House:** on the south side, a Palladian portico with six columns on a high podium of steps.
- **No 1 Poultry:** the striped pink and yellow postmodern corner between Poultry and Queen Victoria Street. It is
  listed, so it survives, with 300 years of weathering.
- Bank station entrances: stairwells at the corners, still in use.

The route: take in the Bank of England, turn and look across the junction (Royal Exchange, Mansion House, the
eastern towers above), then cross west into Poultry and walk down Cheapside, past St Mary-le-Bow's Wren steeple on
the left, until St Paul's dome fills the end of the street. The video is built up in stages, so the first cut may
only cover the junction. Every stage should end on a good shot.

Walking speed is about 1.3-1.4 m/s, with natural pauses to look at things.

## What the City is like in 2300

The reasoning matters as much as the look, so here it is in full. Stay consistent with it when filling in detail.

**Heritage survives, weathered.** Listed buildings already last centuries here: St Paul's is over 300 years old
today. The Bank, Royal Exchange, Mansion House, St Mary-le-Bow, St Paul's and No 1 Poultry are all still standing,
and repaired many times. Portland stone shows its signature weathering: dark sooty streaks where rain doesn't
wash it, and bleached, sugary-white surfaces where it does. Some stones are replaced and visibly newer. There are
lichens, a few bronze-green copper details, and worn step edges.

**The streets belong to people.** Private cars are long gone from the City, a trend already under way (the 2017
Bank junction scheme and the City's pedestrian-priority plans). Kerbs have been removed and the streets resurfaced as
level, shared spaces of granite setts and big worn York-stone-like slabs, with permeable joints and drainage
channels. The only traffic is bicycles, cargo bikes, and small, low autonomous delivery robots moving at walking
pace. There are bollards, benches and drinking fountains.

**The climate is hotter.** London summers in 2300 are probably like southern France's today: plausibly +3-4C over
pre-industrial temperatures. The City has adapted:
- far more trees: big London planes that are centuries old, plus Mediterranean species such as holm oak, stone
  pine, olive and cork oak, in large planting beds and rain gardens;
- tensioned fabric shade sails and lightweight canopies strung high across narrower streets such as Poultry and
  Cheapside;
- pale, high-albedo paving, and water: drinking fountains and some misting.

**The Walbrook is daylit.** The Walbrook, the buried Roman-era river, runs under this exact spot (beneath the Bank
and down past Mansion House). In 2300 it's open again as a narrow stone channel or rill with running water, as part
of the drainage system, crossing the junction's south side near Mansion House. This is a grounded detail that
rewards people who know the area; keep it modest, maybe a metre wide.

**The sea is higher but the City is dry.** Sea level rise by 2300 is plausibly 1-3 m or more, but Bank sits on a
hill about 12-15 m above sea level, so we don't see it. (The Thames is out of view on this route.)

**New buildings look different, but not alien.** Most 20th- and 21st-century office blocks have been replaced two
or three times. Typical infill in 2300 is mid-rise, because the St Paul's Heights protected views still apply
along Cheapside. Expect:
- facades of stone, terracotta, reclaimed brick and engineered timber, with less glass than today's offices (glass
  boxes cook in this climate), deep window reveals, external fins and shutters for shading, and operable windows;
- green roofs and balcony planting, photovoltaic surfaces that read as dark glazed tiles rather than bolted-on
  panels;
- active ground floors: cafés, shops and workshops with awnings, and people sitting outside.

**The skyline to the east is taller.** The eastern cluster (Bishopsgate, Leadenhall, St Mary Axe) is visible over
the Royal Exchange when looking east. By 2300 it holds a few slender super-tall towers, 300-500 m, with visible sky
gardens and structural lattices, softened by haze. They are not glowing or futuristic; they look like enormous,
calm, well-built objects.

**The technology is mostly invisible.** People most likely use eyewear or other personal devices, so physical
signage and screens are sparse, and there are no billboards. Street lighting hangs on catenary wires. Shopfront
names are short and plausible; avoid real brands.

**There are people.** An empty street is the strongest giveaway of CG. Even a modest crowd helps: people walking
in different directions, some sitting, dressed for heat (light clothes, hats, the odd parasol). They should be
realistic rather than stylised; where they can't be, keep them further away and let motion blur and haze help.

**The day:** a June morning around 10-11 am, warm, with a hazy sun and a bright sky with some cloud. The air has a
little aerial haze, so distant things wash out.

## The camera

This is footage from a head-mounted camera (smart glasses or a chest/head cam), recorded at about eye height
(1.65 m) while walking, at 30 fps. It's what makes or breaks the "real footage" feel, so:

- Step-driven motion: vertical bob of a few centimetres at the step frequency (around 1.8-2 steps a second),
  lateral sway at half that frequency, and a little roll and pitch coupled to them. It shouldn't be sinusoidal and
  perfect: vary it step by step, with heel-strike jolts.
- The head moves independently of the path: glances at landmarks with realistic easing and slight overshoot,
  looking up at tall things, and small idle drift. The bob settles during pauses.
- Light electronic stabilisation, so motion is damped but not removed.
- A wide lens (roughly 24 mm full-frame equivalent), a little barrel distortion and vignetting, slight chromatic
  aberration at the edges, motion blur from a 180-degree shutter, deep focus.
- Imperfect exposure: auto-exposure that lags slightly when the view moves between shade and bright sky, mild
  highlight clipping in the sky, sensor noise and grain, and mild compression softness.

## Deliverables and staging

1. Stills of the key views, rendered locally, to establish the look.
2. A short first cut (about 20-30 s around the junction) at full quality, rendered on a rented GPU.
3. Then extend the walk along Poultry and Cheapside towards St Paul's as budget allows.

Output 1920x1080 at 30 fps as H.264 mp4, plus a small 720p copy for phones.

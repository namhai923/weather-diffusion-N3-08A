"""Prompt, negative prompt, edit strength and ControlNet scale for an EditPlan, and the fit
to CLIP's 77-token limit. Weather and time phrases come first so they are never cut."""

import numpy as np

from .plan import EditPlan

PROMPT_MAX_TOKENS = 77  # CLIP text encoder limit; longer prompts are cut phrase by phrase from the end


def _tier(value: float, tiers: list[tuple[float, str]]) -> str:
    out = ""
    for th, text in tiers:
        if value >= th:
            out = text
    return out


SCENE_ANCHORS = {
    "city street": "same urban city street with existing buildings, sidewalks and traffic lights",
    "highway": "same open multi-lane highway with guardrails and highway signs",
    "residential": "same residential street with houses, trees and parked cars",
    "tunnel": "same enclosed road tunnel with concrete walls and ceiling",
}
SCENE_NEGATIVES = {
    "city street": "open countryside, dirt road, forest",
    "highway": "houses, storefronts, city blocks, sidewalks, pedestrian crossings, intersections",
    "residential": "skyscrapers, multi-lane highway, tunnel",
    "tunnel": "open sky, clouds, sun, blue sky, trees, roadside buildings, falling rain, falling snow",
}


def build_prompt(plan: EditPlan, *, preconditioned: bool = True):
    """(prompt, negative, strength, control_scale) for the plan.

    Weather and time phrases come first, the photo-style and scene-lock phrases last.
    CLIP reads only 77 tokens, and diffuse() cuts whole phrases from the end (fit_tokens),
    so the phrases that set the target condition must never be the ones that get cut."""
    w = plan.weather
    winter = plan.winter
    night_to_day = plan.night_to_day
    lock_scene = plan.locks_scene or night_to_day
    scene = plan.scene if night_to_day else plan.prompt_scene
    wx = []  # weather + time of day: the target condition, kept first
    look = ["realistic dashcam photo"] if lock_scene else [
        "RAW dashcam photograph of a real driving road scene, sharp focus, natural textures, "
        "authentic camera sensor realism"
    ]
    use_scene = scene in SCENE_ANCHORS

    a = w.sun_altitude_angle
    if a < -10:
        if plan.day_to_night:
            wx.append(
                "deep night, dark blue-black sky, warm streetlights, red taillights, reflective lane markings"
            )
        else:
            wx.append("at night, dark night sky, street lights on, car headlights and tail lights glowing")
    elif a < 0:
        wx.append(
            "at dusk just after sunset, warm orange and violet twilight sky, low warm light, "
            "dim blue ambient shadows, car headlights and tail lights on"
        )
    elif night_to_day:
        if plan.tunnel:
            wx.append("natural daylight through the tunnel entrance, softly lit tunnel interior")
        elif plan.heavy_weather or w.cloudiness >= 50:
            wx.append("soft diffuse daytime light, streetlights off")
        elif a < 15:
            wx.append("low warm daylight, soft long shadows, streetlights off")
        else:
            wx.append("natural daytime sunlight, soft directional shadows, neutral colors, streetlights off")
    elif a < 15:
        wx.append("golden hour sunlight, low warm sun, soft natural shadows")
    elif plan.heavy_weather:
        wx.append("daytime")  # no "bright" or "clear visibility": they fight rain, fog and snow
    else:
        wx.append("natural bright daytime lighting, clear road visibility, realistic colors")

    wx.append(_tier(w.precipitation, [
        (10, "light drizzle"),
        (40, "rainy weather, falling rain, raindrops"),
        (75, "heavy rain downpour, falling rain, wet road mist"),
    ]))

    wx.append(_tier(w.fog_density, [
        (15, "subtle atmospheric haze in the far distance"),
        (45, "foggy weather, misty road visibility"),
        (75, "dense thick fog, heavy atmospheric mist, low visibility"),
    ]))

    if winter:
        if plan.tunnel:
            wx.append("road tunnel, wet asphalt near the entrance, snow outside")
        else:
            surface = "highway shoulders" if scene == "highway" else "sidewalks and roadside"
            wx.append(_tier(w.snow, [
                (0, f"light snowfall, dusting on {surface}"),
                (50, f"falling snow, snow-covered {surface}, slushy road"),
                (75, f"dense snowfall, thick snow on {surface}, slushy tire tracks"),
            ]))
    if lock_scene:
        if use_scene:
            look.append(scene)
        look.append("same vehicles, lane layout and camera viewpoint")

    if not winter:  # snow outside the winter prior, including night -> day
        wx.append(_tier(w.snow, [
            (20, "light snowfall, sparse falling snowflakes, lightly dusted snow on sidewalks and roadside"),
            (50, "falling snow, snow-covered sidewalks and roadside, slushy wet road"),
            (75, "heavy blizzard snowfall, thick snow-covered roadside, trees and rooftops, slushy wet road"),
        ]))

    effective_wetness = max(w.wetness, w.precipitation * 0.9, w.snow * 0.4)
    wx.append(_tier(effective_wetness, [
        (20, "damp asphalt road"),
        (50, "wet asphalt road with reflections"),
        (80, "soaked wet road, water puddles, tire reflections"),
    ]))

    if not (night_to_day and plan.tunnel):
        if a >= 0 and w.cloudiness < 20 and w.fog_density < 25 and w.precipitation < 10 and w.snow < 20:
            wx.append("clean bright blue daytime sky with subtle natural wisps of white clouds")
        else:
            wx.append(_tier(w.cloudiness, [
                (20, "partly cloudy sky"),
                (50, "cloudy overcast sky"),
                (80, "heavy overcast grey sky"),
            ]))

    prompt = ", ".join(p for p in wx + look if p)

    # Negative: condition-specific phrases first, then object/scene lock, then generic quality.
    negative_parts = []
    if night_to_day:
        negative_parts.append("nighttime, glowing streetlights, headlight beams, orange lamp cast, lens flare")
    if plan.snow_cover:
        negative_parts.append("summer greenery, oversized snowflakes, featureless white road")
    if plan.day_to_night:
        negative_parts.append("daylight, bright sky, hard sun shadows, gray daylight, oversized light halos")
    if w.precipitation >= 25:
        negative_parts.append("dry road, dry asphalt, sunny, blue sky, hard shadows")
    if w.snow >= 30:
        negative_parts.append("dry road, green leaves, summer")
    if w.fog_density >= 45:
        negative_parts.append("clear visibility, sharp distant horizon")
    if lock_scene:
        negative_parts.append("changed vehicles, warped lane markings, shifted camera")
    negative_parts.append("deformed cars, moved vehicles, added cars, removed cars")
    negative_parts.append("cartoon, cgi, painting, blurry")  # short core; the long quality list is last
    if use_scene:
        negative_parts.append("changed buildings, altered road geometry, " + SCENE_NEGATIVES[scene])
    if a >= 0 and not night_to_day:
        negative_parts.append(
            "nighttime, dark night road, glowing orange street lights, car headlight beams on road, "
            "night glare, lens flare, dusk"
        )
    elif a < -10:
        negative_parts.append(
            "bright daylight, sunny blue sky, harsh noon sunlight, daytime shadows, overexposed white sky, "
            "flat grey ambient lighting, 3d simulation, video game, carla simulator, matte grey surfaces, "
            "unlit dead taillights, green sky halo"
        )
    negative_parts.append(
        "anime, 3d render, illustration, plastic texture, "
        "muddy, grainy noise, jpeg macroblocks, dark halo around buildings, black outline, "
        "banding, hallucinated skyscrapers, text, watermark"
    )
    negative = ", ".join(negative_parts)

    weather_change = max(
        w.precipitation / 100.0,
        w.fog_density / 110.0,
        w.snow / 90.0,
        w.wetness / 130.0,
        w.cloudiness / 180.0,
    )
    # Enough strength (0.55) for Realistic Vision V5.1 to synthesize crisp daytime surfaces,
    # while Canny + Depth + early-stopped Tile hold the layout.
    if plan.night_to_day:
        base_strength = 0.55 if preconditioned else 0.68
        strength = float(np.clip(base_strength + 0.06 * weather_change, 0.50, 0.62 if preconditioned else 0.74))
        control_scale = float(np.clip(0.96 + 0.10 * weather_change, 0.92, 1.12))
    elif plan.day_to_night:
        base_strength = 0.50 if preconditioned else 0.72
        strength = float(np.clip(base_strength + 0.08 * weather_change, 0.46, 0.60 if preconditioned else 0.78))
        control_scale = float(np.clip(0.96 + 0.10 * weather_change, 0.92, 1.12))
    elif winter:
        base_strength = 0.42 if preconditioned else 0.48
        strength = float(np.clip(base_strength + 0.17 * weather_change, 0.40, 0.60))
        control_scale = float(np.clip(0.96 + 0.10 * weather_change, 0.92, 1.12))
    elif plan.path in ("day_to_dusk", "time_change"):
        strength = float(np.clip(0.46 + 0.10 * weather_change, 0.42, 0.58))
        control_scale = float(np.clip(0.94 + 0.12 * weather_change, 0.90, 1.10))
    else:
        strength = float(np.clip(0.36 + 0.22 * weather_change, 0.34, 0.58))
        control_scale = float(np.clip(0.92 + 0.15 * weather_change, 0.88, 1.12))

    return prompt, negative, strength, control_scale


def fit_tokens(tokenizer, text: str, max_len: int = PROMPT_MAX_TOKENS) -> tuple[str, list[str]]:
    """CLIP silently truncates past 77 tokens. Drop whole comma phrases from the end instead,
    print them, and return them so meta records what the model never saw."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    dropped: list[str] = []
    if tokenizer is None:
        return text, dropped
    while len(parts) > 1 and len(tokenizer(", ".join(parts)).input_ids) > max_len:
        dropped.insert(0, parts.pop())
    if dropped:
        print(f"[weather_gen] prompt over {max_len} tokens, dropped: {', '.join(dropped)}")
    return ", ".join(parts), dropped

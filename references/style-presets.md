# Style Presets, Transitions & Cross-Platform Layout Guide

## 1. Built-In Studio Style Presets (`style_preset`)

Set `"style_preset": "<name>"` on any episode in `project.json`. Any individual field
(`grade`, `grain`, `accent_rgb`, `flash_rgb`, `shake_mult`, `rgb_split`, `zoom_mult`,
`snow`, `title_font_role`, `transition_mode`, `title_font_path`) can be overridden under
`"style": { ... }`.

| Preset | Best For | Color Grade & Mood | Motion / FX Profile | Font Role |
| :--- | :--- | :--- | :--- | :--- |
| `hk_noir` | HK action, gun-fu, noir thriller, rap/phonk | Teal shadows, tungsten orange highlights, crisp contrast | High shake (`0.78`), RGB split (`4px`), punchy zoom (`1.05`) | `bold_cn` |
| `sweet_pastel` | Youth romance, sweet pop, campus, slice-of-life | Warm Kodak Portra peach, rosy bright highlights | Light shake (`0.45`), lively zoom (`1.10`), soft flash | `round_cn` |
| `guofeng_jade` | Chinese fantasy animation, wuxia, DJ guofeng | Jade cyan + vermilion lantern gold, dramatic clarity | Balanced shake (`0.55`), RGB split (`3px`), golden flash | `serif_cn` |
| `indie_warm` | Freedom/running montages, road trips, indie pop | Punchy Kodak 2383 sunlit cinema warmth | Agile shake (`0.45`), warm amber accent | `en_bold` |
| `starlight_dream` | Anime miracles, Makoto Shinkai, synth-pop, New Year | Luminous teal-violet sky + golden rim glow | Gentle shake (`0.35`), cyan-sky flash, crisp grain (`1.4`) | `en_bold` |
| `winter_gold` | Winter/Christmas classics, retro 80s ballads | Frosted blue shadows + cozy warm gold + **live snow bokeh** | Minimal shake (`0.12`), zero RGB split, silky dissolves | `en_serif` |
| `cyber_neon` | Cyberpunk, sci-fi, racing, EDM/synthwave | Deep indigo shadows + electric cyan highlights | Strong shake (`0.72`), high RGB split (`5px`), zoom (`1.08`) | `en_bold` |
| `retro_film` | 90s nostalgia, Wong Kar-wai, vintage romance | Warm faded print + pronounced film grain (`3.0`) | Restrained shake (`0.25`), romantic dissolves | `serif_cn` |

---

## 2. Transition Vocabulary (`storyboard` 3rd element)

Use musical restraint — mix clean cuts with deliberate accent transitions rather than
putting heavy FX on every single cut:

- `none` — Opening shot (shot #1).
- `clean_cut` — Crisp frame-accurate beat cut with subtle bass zoom pulse (backbone of narrative flow).
- `soft_flash` — Subtle translucent cinema light flash + gentle zoom bloom (emotional highs & chorus hooks).
- `snap_zoom` — Punchy kinetic zoom-in + slight chromatic split (climax action bursts).
- `drop_boom` — Heavy bass-drop impact: strongest zoom punch, flash bloom, RGB split, damped camera shake, paired with `drop_text` kinetic banner.
- `whip_left` / `whip_right` / `whip_up` / `whip_down` — 4-frame cubic ease-in-out whip-pan with directional motion blur (use sparingly at major phrase/bar boundaries).
- `dissolve` — Silky 4-frame cross-dissolve (ideal for Act 1 buildup, Act 4 cooldown, and romantic ballads like `winter_gold`).

---

## 3. Cross-Platform Format & Safe-Zone Presets (`aspect`)

| Target Platform | Recommended `aspect` | Output Resolution | Cinema Matte (`bar_h`) | HUD & Safe-Zone Placement |
| :--- | :--- | :--- | :--- | :--- |
| **Bilibili / YouTube / Xigua / Douyin Horizontal** | `16:9` | `1920×1080 @ 30fps` | `88px` (2.12:1 theatrical cinema matte; masks top-corner source watermarks) | Music badge + 4-bar equalizer anchored cleanly inside bottom-left matte bar (`y=1014`). |
| **Douyin / TikTok / Xiaohongshu / Reels / Shorts Vertical** | `9:16` | `1080×1920 @ 30fps` | `150px` top & bottom matte bars | Title auto-fits `<=84%` width at upper-center (`y=45%`); Music badge + live equalizer anchored inside **top matte bar** so platform bottom captions and right-side like/comment icons never collide! |
| **Multi-Platform Simultaneous Delivery** | `both` | Renders both `16:9` and `9:16` (adds `_9x16竖屏` suffix automatically) | Auto per aspect | Shared beat grids, audio masters, and storyboards; separate hashed chunk caches per aspect. |

"""Colours, fonts and page scripts. The palette and style come from Fluxxen (ui/theme.py there)."""

from html import escape
from urllib.parse import quote

import gradio as gr

BACKGROUND = "#000111"
PANEL = "#2B2B2B"
TEXT = "#F4F6F8"
MUTED = "#9CA3AF"
ACCENT = "#FFFF00"  # the main action
ACCENT_2 = "#00FFFF"  # selected
WARNING = "#FAA307"
LINE = "#4A4A4A"

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill_dark=BACKGROUND,
    body_text_color_dark=TEXT,
    body_text_color_subdued_dark=MUTED,
    background_fill_primary_dark=BACKGROUND,
    background_fill_secondary_dark=PANEL,
    block_background_fill_dark=PANEL,
    block_border_width="0px",
    block_label_background_fill_dark=PANEL,
    block_label_text_color_dark=MUTED,
    block_title_text_color_dark=TEXT,
    block_info_text_color_dark=MUTED,
    border_color_primary_dark="#3A3A3A",
    input_background_fill_dark=BACKGROUND,
    input_border_color_dark=LINE,
    input_border_width="1px",
    input_border_color_focus_dark=ACCENT,
    input_placeholder_color_dark=MUTED,
    button_primary_background_fill_dark=ACCENT,
    button_primary_background_fill_hover_dark="#E6E600",
    button_primary_text_color_dark=BACKGROUND,
    button_primary_border_color_dark=ACCENT,
    button_primary_border_color_hover_dark=ACCENT,
    button_secondary_background_fill_dark=BACKGROUND,
    button_secondary_background_fill_hover_dark=PANEL,
    button_secondary_text_color_dark=TEXT,
    button_cancel_background_fill_dark=BACKGROUND,
    button_cancel_background_fill_hover_dark=PANEL,
    button_cancel_text_color_dark=WARNING,
    checkbox_background_color_dark=BACKGROUND,
    checkbox_background_color_selected_dark=ACCENT_2,
    checkbox_border_color_selected_dark=ACCENT_2,
    checkbox_label_background_fill_dark=BACKGROUND,
    checkbox_label_background_fill_selected_dark=BACKGROUND,
    slider_color_dark=ACCENT_2,
    color_accent=ACCENT_2,
    color_accent_soft_dark="#0B2F3A",
    link_text_color_dark=ACCENT_2,
    link_text_color_hover_dark=TEXT,
)

CLOSE_ICON = "data:image/svg+xml," + quote(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' "
    "stroke-linecap='round'><path d='M6 6l12 12M18 6 6 18'/></svg>"
)

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600&display=swap');
.gradio-container {{ width: 100% !important; max-width: 1100px !important; margin: 0 auto !important; }}
footer {{ opacity: .35; }}
#title h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.1rem; font-weight: 600;
  letter-spacing: .14em; text-transform: uppercase; color: {TEXT}; margin: 0; }}
#top {{ align-items: center; justify-content: space-between; }}
#top > * {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }}
#openers {{ gap: 8px; flex-wrap: nowrap; }}
#top > #openers {{ width: max-content !important; }}
#openers button {{ flex: 0 0 auto; width: auto; background: {PANEL}; }}
button.secondary, button.stop {{ border: 1px solid {LINE}; }}
button.secondary:hover {{ border-color: {ACCENT_2}; }}
button.stop {{ border-color: {WARNING}; }}

/* The model picker, and what the chosen model is good at. */
#model-bar {{ align-items: center; gap: 16px; padding: 12px 14px; border-radius: 6px; background: {PANEL}; }}
#model-bar .block {{ padding: 0; }}
#model-note p {{ font-size: .85rem; color: {MUTED}; margin: 0; }}

/* The side panel. The page's root says which one is open, if any. On a narrow screen it goes on top. */
#page {{ flex-wrap: nowrap; align-items: flex-start; }}
#main {{ flex: 1 1 0 !important; min-width: 0 !important; }}
#side {{ display: none; flex: 0 0 320px !important; position: sticky; top: 12px; max-height: calc(100vh - 24px);
  overflow-y: auto; flex-wrap: nowrap; padding: 14px; border-radius: 6px; background: {PANEL}; scroll-margin: 12px; }}
#side .block {{ padding-left: 0; padding-right: 0; }}
.side-panel h2 {{ font-size: 1.05rem; margin: 0; min-height: 36px; line-height: 36px; }}
#close-panel {{ position: absolute; top: 14px; right: 14px; z-index: 2; width: 36px; min-width: 36px; height: 36px;
  padding: 0; font-size: 0; }}
#close-panel::before {{ content: ""; width: 20px; height: 20px; background: currentColor;
  mask: url("{CLOSE_ICON}") center / contain no-repeat; }}
#close-panel:hover {{ color: {ACCENT_2}; }}
.model-button {{ width: auto; min-width: 130px !important; align-self: flex-start; margin: -10px 0 12px 12px; }}

/* What is being downloaded or loaded. Not on the Space. */
#downloads:not(:has(.download)) {{ display: none; }}
#downloads .html-container {{ padding: 0; }}
.download {{ padding: 8px 12px 10px; border-radius: 4px; background: {PANEL}; }}
.download span {{ font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: {TEXT}; overflow-wrap: anywhere; }}
.download .track {{ height: 4px; margin-top: 6px; border-radius: 2px; background: {LINE}; overflow: hidden; }}
.download .fill {{ height: 100%; background: {ACCENT_2}; }}
.download .fill.unknown {{ width: 100%; opacity: .7; animation: wait 1.8s ease-in-out infinite; }}
@keyframes wait {{ 50% {{ opacity: .25; }} }}
@media (prefers-reduced-motion: reduce) {{ .download .fill {{ animation: none !important; }} }}
.model {{ padding: 12px 0; border-top: 1px solid {LINE}; }}
.model a.name {{ padding: 0; color: {TEXT}; text-decoration: none; }}
.model a.name:hover {{ color: {ACCENT_2}; }}
.model .state {{ font-size: .85rem; color: {MUTED}; margin-top: 2px; }}
@media (max-width: 860px) {{
  #page {{ flex-direction: column-reverse; align-items: stretch; }}
  #main, #side {{ flex: 0 0 auto !important; width: 100%; }}
  #side {{ position: relative; top: 0; max-height: none; }}
  #model-bar {{ flex-direction: column; align-items: stretch; gap: 8px; }}
}}

.section-title p {{ font-family: 'Space Grotesk', sans-serif; font-size: .8rem !important; font-weight: 600;
  text-transform: uppercase; letter-spacing: .1em; color: {TEXT} !important; margin: 0 0 4px !important; }}
.hint, .hint p {{ font-size: .85rem !important; color: {MUTED} !important; }}
.status p {{ font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: {MUTED}; min-height: 1.4em; }}
.status strong {{ color: {TEXT}; }}
.go {{ font-family: 'Space Grotesk', sans-serif; letter-spacing: .08em; text-transform: uppercase; min-height: 48px; }}
.chips {{ flex-wrap: wrap !important; gap: 6px !important; }}
.chips .chip {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; border-radius: 999px !important;
  font-size: .85rem !important; font-weight: 400; padding: 5px 14px !important; }}
.chips .chip:hover {{ border-color: {ACCENT_2} !important; color: {ACCENT_2} !important; }}
.speaker-slot {{ border: 1px solid {LINE}; border-radius: 6px; padding: 12px !important; }}
.line-row {{ border-bottom: 1px solid {LINE}; padding: 6px 0 !important; align-items: center !important; }}
.line-text {{ flex: 3 1 0 !important; font-size: .9rem; }}
.line-audio {{ flex: 2 1 0 !important; min-width: 220px !important; }}
.line-redo {{ flex: 0 0 auto !important; min-width: 70px !important; }}
:focus-visible {{ outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}
"""

# These go in the page's head because Gradio puts its own container in front of every rule in CSS.
HEAD = f"""
<style>
/* Gradio hides what sticks out in a way that would stop the side panel from staying in view. */
.gradio-container {{ overflow: clip visible !important; }}
:root[data-panel] .gradio-container {{ max-width: 1440px !important; }}
.side-panel {{ display: none !important; }}
:root[data-panel] #side {{ display: flex !important; }}
:root[data-panel=models] #models-panel, :root[data-panel=settings] #settings-panel {{ display: flex !important; }}
:root[data-panel=models] #open-models, :root[data-panel=settings] #open-settings {{
  border-color: {ACCENT_2} !important; color: {ACCENT_2} !important; }}
</style>
""" + """
<script>
(() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "dark") {
    url.searchParams.set("__theme", "dark");
    window.location.replace(url);
    return;
  }
  // Open a side panel, or close it if it is open already.
  window.voiceLabPanel = (name) => {
    const root = document.documentElement;
    if (!name || root.dataset.panel === name) delete root.dataset.panel;
    else root.dataset.panel = name;
    document.querySelectorAll("#openers button").forEach((button) =>
      button.setAttribute("aria-expanded", button.id === `open-${root.dataset.panel}`));
  };
})();
</script>
"""


def download_bar(text, fraction=None):
    """A line of text over a thin bar, which pulses if nobody knows how long it takes."""
    if fraction is None:
        fill, value = '<div class="fill unknown"></div>', ""
    else:
        fill, value = f'<div class="fill" style="width: {fraction:.1%}"></div>', f' aria-valuenow="{fraction * 100:.0f}"'
    return (
        f'<div class="download"><span>{escape(text)}</span><div class="track" role="progressbar" '
        f'aria-label="{escape(text)}" aria-valuemin="0" aria-valuemax="100"{value}>{fill}</div></div>'
    )

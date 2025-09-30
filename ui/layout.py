from __future__ import annotations

import gradio as gr


from ui.theme import HUB_CSS, LOGO_HTML


# Tiny JS to toggle dark mode and swap the icon

THEME_TOGGLE_JS = r"""

() => {

  const b = document.querySelector('#theme-toggle button, #theme-toggle');

  const body = document.body;

  const dark = body.classList.toggle('dark');

  if (b) b.innerText = dark ? '☀️' : '🌙';

}

"""


def build_hub(app_title: str = "Synthetic Content Detection Hub", dark_default: bool = True, css_logo: bool = True):

    """

    Returns a dict of components and the outer demo Blocks.

    Pages:

      - landing

      - page_image

      - page_video

      - page_text

    """

    with gr.Blocks(css=HUB_CSS, title=app_title, theme=gr.themes.Soft(primary_hue="blue")) as demo:

        # (Optional) default to dark on first paint, very lightweight

        if dark_default:

            gr.HTML(

                "<script>document.addEventListener('DOMContentLoaded',()=>document.body.classList.add('dark'));</script>",

                visible=False

            )


        # ---------------- Top bar ----------------

        with gr.Row(elem_id="hub-topbar"):

            # # Left spacer (for perfect centering)
            #
            # left_spacer = gr.HTML("&nbsp;", elem_id="hub-left")
            #
            # # Centered title
            #
            # title_md = gr.Markdown(f"# {app_title}", elem_id="hub-title")
            #
            # # Right controls: theme toggle + logo
            #
            # with gr.Row(elem_id="hub-right"):
            #
            #     btn_theme = gr.Button("☀️" if dark_default else "🌙", elem_id="theme-toggle", variant="secondary")

                logo_html = gr.HTML('''

        <div style="display:flex; align-items:center; margin-left:10px;">
            <div style="transform: scale(3.2); transform-origin: top left;">
                <svg viewBox="0 0 350 140" xmlns="http://www.w3.org/2000/svg">

          <defs>

            <linearGradient id="shieldGradient" x1="0%" y1="0%" x2="100%" y2="100%">

              <stop offset="0%" style="stop-color:#4285f4;stop-opacity:1" />

              <stop offset="50%" style="stop-color:#1a73e8;stop-opacity:1" />

              <stop offset="100%" style="stop-color:#0d47a1;stop-opacity:1" />

            </linearGradient>

            <linearGradient id="scannerGradient" x1="0%" y1="0%" x2="100%" y2="0%">

              <stop offset="0%" style="stop-color:#ea4335;stop-opacity:0" />

              <stop offset="50%" style="stop-color:#ea4335;stop-opacity:1" />

              <stop offset="100%" style="stop-color:#ea4335;stop-opacity:0" />

            </linearGradient>

            <linearGradient id="textGradient" x1="0%" y1="0%" x2="100%" y2="0%">

              <stop offset="0%" style="stop-color:#4285f4;stop-opacity:1" />

              <stop offset="33%" style="stop-color:#ea4335;stop-opacity:1" />

              <stop offset="66%" style="stop-color:#fbbc04;stop-opacity:1" />

              <stop offset="100%" style="stop-color:#34a853;stop-opacity:1" />

            </linearGradient>

            <pattern id="forensicPattern" x="0" y="0" width="8" height="8" patternUnits="userSpaceOnUse">

              <rect width="8" height="8" fill="none"/>

              <circle cx="4" cy="4" r="0.5" fill="#fbbc04" opacity="0.3"/>

            </pattern>

          </defs>

          <path d="M30 25 Q30 15 40 15 L80 15 Q90 15 90 25 L90 85 Q90 100 75 105 L45 105 Q30 100 30 85 Z" 

            fill="url(#shieldGradient)" stroke="#dadce0" stroke-width="2"/>

          <rect x="32" y="18" width="56" height="85" fill="url(#forensicPattern)"/>

          <circle cx="60" cy="50" r="18" fill="none" stroke="#fbbc04" stroke-width="3"/>

          <circle cx="60" cy="50" r="12" fill="rgba(251,188,4,0.1)" stroke="#fbbc04" stroke-width="1" stroke-dasharray="2,2"/>

          <line x1="74" y1="64" x2="85" y2="75" stroke="#fbbc04" stroke-width="3" stroke-linecap="round"/>

          <rect x="50" y="45" width="20" height="2" fill="url(#scannerGradient)">

            <animateTransform attributeName="transform" type="translate" 

                      values="0,0; 0,10; 0,0" dur="2s" repeatCount="indefinite"/>

          </rect>

          <g transform="translate(35,30)">

            <rect width="12" height="9" fill="#34a853" rx="1" opacity="0.8"/>

            <rect width="8" height="6" x="2" y="1.5" fill="white" rx="0.5"/>

            <circle cx="4" cy="4" r="1" fill="#34a853"/>

            <text x="6" y="15" font-family="monospace" font-size="6" fill="#5f6368">IMG</text>

          </g>

          <g transform="translate(35,60)">

            <rect width="12" height="9" fill="#ea4335" rx="1" opacity="0.8"/>

            <polygon points="5,3 5,8 9,5.5" fill="white"/>

            <text x="6" y="15" font-family="monospace" font-size="6" fill="#5f6368">VID</text>

          </g>

          <g transform="translate(35,90)">

            <rect width="12" height="9" fill="#4285f4" rx="1" opacity="0.8"/>

            <g stroke="white" stroke-width="0.5">

              <line x1="3" y1="3" x2="9" y2="3"/>

              <line x1="3" y1="5" x2="8" y2="5"/>

              <line x1="3" y1="7" x2="9" y2="7"/>

            </g>

            <text x="6" y="15" font-family="monospace" font-size="6" fill="#5f6368">TXT</text>

          </g>

          <g transform="translate(75,35)">

            <circle cx="0" cy="0" r="3" fill="#ea4335"/>

            <text x="0" y="1" font-family="Arial" font-size="4" fill="white" text-anchor="middle">AI</text>

          </g>

          <g transform="translate(75,55)">

            <circle cx="0" cy="0" r="3" fill="#34a853"/>

            <text x="-1" y="1" font-family="Arial" font-size="3" fill="white" text-anchor="middle">NAT</text>

          </g>

          <g stroke="#fbbc04" stroke-width="1" fill="none" opacity="0.6">

            <path d="M95 40 Q100 35 105 40 Q110 45 115 40">

              <animate attributeName="d" values="M95 40 Q100 35 105 40 Q110 45 115 40;M95 40 Q100 45 105 40 Q110 35 115 40;M95 40 Q100 35 105 40 Q110 45 115 40" dur="1.5s" repeatCount="indefinite"/>

            </path>

            <path d="M95 50 Q100 45 105 50 Q110 55 115 50">

              <animate attributeName="d" values="M95 50 Q100 45 105 50 Q110 55 115 50;M95 50 Q100 55 105 50 Q110 45 115 50;M95 50 Q100 45 105 50 Q110 55 115 50" dur="1.8s" repeatCount="indefinite"/>

            </path>

          </g>

          <g transform="translate(95,70)" font-family="monospace" font-size="4" fill="#5f6368">

            <text x="0" y="0">MD5:</text>

            <text x="0" y="6">A1B2</text>

            <text x="0" y="12">SHA:</text>

            <text x="0" y="18">9F3E</text>

          </g>

          <text x="140" y="35" font-family="Arial, sans-serif" font-size="22" font-weight="bold" fill="url(#textGradient)">ForensicAI</text>

          <text x="140" y="55" font-family="Arial, sans-serif" font-size="14" fill="#5f6368">Multi-Modal Detection & Analysis</text>

          <text x="140" y="75" font-family="Arial, sans-serif" font-size="12" fill="#80868b">Digital Evidence Platform</text>

          <g transform="translate(140,90)">

            <rect width="80" height="12" fill="none" stroke="#dadce0" stroke-width="1" rx="2"/>

            <rect width="25" height="8" x="2" y="2" fill="#34a853" rx="1"/>

            <text x="4" y="8" font-family="Arial" font-size="6" fill="white">VERIFIED</text>

            <circle cx="35" cy="6" r="2" fill="#fbbc04"/>

            <circle cx="45" cy="6" r="2" fill="#fbbc04"/>

            <circle cx="55" cy="6" r="2" fill="#dadce0"/>

          </g>

          <g transform="translate(280,80)" stroke="#4285f4" stroke-width="0.5" fill="none" opacity="0.7">

            <ellipse cx="15" cy="10" rx="8" ry="12"/>

            <ellipse cx="15" cy="10" rx="6" ry="9"/>

            <ellipse cx="15" cy="10" rx="4" ry="6"/>

            <ellipse cx="15" cy="10" rx="2" ry="3"/>

          </g>

          <circle cx="320" cy="100" r="3" fill="#34a853"/>

          <circle cx="330" cy="100" r="3" fill="#34a853"/>

          <circle cx="340" cy="100" r="3" fill="#fbbc04"/>

                </svg>

            </div>
        
        </div>

        ''', elem_id="hub-logo")

            # Center: title
        title_md = gr.Markdown(f"# {app_title}", elem_id="hub-title")

        # Right: theme toggle button
        with gr.Row(elem_id="hub-right"):
            btn_theme = gr.Button("☀️" if dark_default else "🌙",
                                  elem_id="theme-toggle",
                                  variant="secondary")


        # Bind theme toggle JS here (keeps app.py unchanged)

        btn_theme.click(None, js=THEME_TOGGLE_JS)


        # ---------------- Landing ----------------

        with gr.Column(visible=True, elem_id="landing") as landing:

            gr.Markdown(

                "Choose what you want to check for **synthetic (AI-generated)** content.",

                elem_id="hub-subtitle",

            )

            with gr.Row(elem_id="hub-cards"):

                with gr.Column(elem_id="card"):

                    gr.Markdown("### Synthetic Image Detection")

                    btn_go_image = gr.Button("Start Image Check", variant="primary", elem_id="cta")

                with gr.Column(elem_id="card"):

                    gr.Markdown("### Synthetic Video Detection")

                    btn_go_video = gr.Button("Start Video Check", variant="primary", elem_id="cta")

                with gr.Column(elem_id="card"):

                    gr.Markdown("### Synthetic Text Detection")

                    btn_go_text = gr.Button("Start Text Check", variant="primary", elem_id="cta")


        # ---------------- Image Page ---------------
        with gr.Column(visible=False, elem_id="page-image") as page_image:
            with gr.Row():
                gr.Markdown("## Image Check")
                btn_back_from_img = gr.Button("← Back", elem_id="back-btn")

            with gr.Row():
                img_input = gr.Image(label="Upload an image", type="pil", elem_id="tight")

            with gr.Row():
                i_ckpt_path = gr.Textbox(label="Model checkpoint (.ckpt / .pt)", placeholder="Path to image model",value="checkpoints/multiple_resnet50-epoch=59.ckpt", lines=1)

            with gr.Row():
                i_device = gr.Dropdown(["auto","cpu","cuda"], value="auto", label="Device")
                i_threshold = gr.Slider(0.05, 0.95, value=0.50, step=0.01, label="Decision threshold")
                img_btn = gr.Button("Analyze Image", variant="primary")

            # NEW: DKL + inducing paths
            with gr.Row():
                i_dkl_ckpt_path = gr.Textbox(label="DKL checkpoint (.ckpt)", placeholder="/path/to/dkl_model.ckpt",value="checkpoints/dkl_model_v1_combined_dataset-epoch=09.ckpt",lines=1)
                # i_inducing_path = gr.Textbox(label="Inducing points (.pt)", placeholder="/path/to/inducing_points.pt",value="checkpoints/inducing_features.pt", lines=1)

            # Fisher thresholds (inverse)
            with gr.Row():
                i_uq_thr_total = gr.Number(value=0.0024100505549871274, label="UQ threshold — 1 / Total Fisher (accept if <)")
                i_uq_thr_frob = gr.Number(value=0.010835060861957227, label="UQ threshold — 1 / Frobenius (accept if <)")
                i_uq_thr_entropy = gr.Number(value=0.3370312841252959, label="UQ threshold — 1 / Entropy (accept if <)")

            # NEW: GP threshold
            with gr.Row():
                i_gp_thr_var = gr.Number(value=0.07583258325832584, label="UQ threshold — GP Variance (accept if <)")

            # MC Dropout config + thresholds
            with gr.Row():
                i_mc_samples = gr.Number(value=20, label="MC Dropout samples (passes)")
                i_mc_temp = gr.Number(value=5.0, label="MC temperature (T)")
                i_mc_thr_entropy = gr.Number(value=6.836786925070622e-05, label="UQ threshold — MC Entropy of Expected (accept if <)")
                i_mc_thr_knowledge = gr.Number(value=5.444719903611622e-05, label="UQ threshold — MC Knowledge Unc. (accept if <)")

            # Combined uncertainty
            with gr.Row():
                i_scaler_path = gr.Textbox(value="checkpoints/standard_scaler_full.pkl", label="(Optional) StandardScaler .pkl")
                i_combined_thr = gr.Number(value=10.0, label="Combined Uncertainty threshold (accept if <)")

            img_gallery = gr.Gallery(label="Result", columns=1, height=280)
            img_html = gr.HTML(label="Summary")

        

        # ---------------- Video Page ----------------

        with gr.Column(visible=False, elem_id="page-video") as page_video:

            with gr.Row():

                gr.Markdown("## Video Check")

                btn_back_from_vid = gr.Button("← Back", elem_id="back-btn")

            with gr.Group():

                v_video_file = gr.File(label="Upload a video")

                with gr.Row():

                    v_model_kind = gr.Dropdown(

                        ["Mixed Model","Video Model"],

                        value="Mixed Model",

                        label="Choose model",

                    )

                    v_ckpt_path = gr.Textbox(label="Mixed model (.pt)", placeholder="/path/to/best.pt")

                    v_device = gr.Dropdown(["auto","cpu","cuda"], value="auto", label="Device")

                    v_threshold = gr.Slider(0.05, 0.95, value=0.45, step=0.01, label="Decision threshold")


                with gr.Accordion("Advanced extraction settings (optional)", open=False):

                    with gr.Row():

                        v_interval = gr.Slider(5, 120, value=30, step=1, label="Fixed frame stride")

                        v_motion_sens = gr.Slider(1.1, 3.0, value=1.5, step=0.05, label="Motion sensitivity")

                        v_lm_jitter = gr.Slider(0.001, 0.02, value=0.005, step=0.001, label="Face jitter threshold")

                    with gr.Row():

                        v_entropy_top = gr.Slider(5, 50, value=10, step=1, label="Top entropy frames")

                        v_scene_thr = gr.Slider(0.1, 1.0, value=0.35, step=0.05, label="Scene-change threshold")

                        v_sample_n = gr.Slider(1, 60, value=10, step=1, label="Freq. sample stride")

                        v_z_sigma = gr.Slider(0.5, 4.0, value=2.0, step=0.1, label="Hybrid Z-threshold")


                v_config_file = gr.File(label="(Optional) Config file", visible=False)

                v_process_btn = gr.Button("Analyze Video", variant="primary")


            with gr.Tabs(elem_id="tabs"):

                with gr.TabItem("Frames"):

                    # Stats display

                    v_stats = gr.HTML(label="Extraction Statistics")

                    

                    # Training-aligned uniform frames (for inference)

                    with gr.Row():

                        v_uniform_g = gr.Gallery(label=" Extracted Frames (Used for Prediction)", 

                                               columns=4, height=220, 

                                               allow_preview=True, preview=True, object_fit="contain")

                    

                    # Other frame types

                    with gr.Row():

                        with gr.Column():

                            v_i_g = gr.Gallery(label="I-Frames", columns=4, height=200, 

                                             allow_preview=True, preview=True, object_fit="contain")

                        with gr.Column():

                            v_m_g = gr.Gallery(label="Motion Frames", columns=4, height=200,

                                             allow_preview=True, preview=True, object_fit="contain")

                    

                    with gr.Row():

                        with gr.Column():

                            v_lm_g = gr.Gallery(label="Face Jitter Frames", columns=4, height=200,

                                              allow_preview=True, preview=True, object_fit="contain")

                        with gr.Column():

                            v_fx_g = gr.Gallery(label="Fixed Interval Frames", columns=4, height=200,

                                              allow_preview=True, preview=True, object_fit="contain")

                    

                    with gr.Row():

                        with gr.Column():

                            v_en_g = gr.Gallery(label="High Entropy Frames", columns=4, height=200,

                                              allow_preview=True, preview=True, object_fit="contain")

                        with gr.Column():

                            v_sc_g = gr.Gallery(label="Scene Change Frames", columns=4, height=200,

                                              allow_preview=True, preview=True, object_fit="contain")


                with gr.TabItem("Frequency Analysis"):

                    v_plot = gr.Plot(label="Hybrid Score")

                    v_anomaly_dd = gr.Dropdown(label="Jump to anomaly", choices=[])

                    v_show_fr = gr.Image(label="Selected frame")

                with gr.TabItem("Report"):

                    v_report_html = gr.HTML()

                with gr.TabItem("Logs"):

                    v_logs = gr.Textbox(lines=10)


            v_out_dir = gr.Textbox(label="Output folder")

            v_verdict_html = gr.HTML(label="Overall Prediction")


        # ---------------- Text Page ----------------

        with gr.Column(visible=False, elem_id="page-text") as page_text:

            with gr.Row():

                gr.Markdown("## Text Check")

                btn_back_from_txt = gr.Button("← Back", elem_id="back-btn")

            t_input = gr.Textbox(label="Paste text here", lines=6, placeholder="Paste the text you want to check...")

            with gr.Row():

                t_ckpt_path = gr.Textbox(label="(Optional) Text model path", placeholder="/path/to/text-model.pt")

                t_device = gr.Dropdown(["auto","cpu","cuda"], value="auto", label="Device")

                t_threshold = gr.Slider(0.05, 0.95, value=0.50, step=0.01, label="Decision threshold")

            t_btn = gr.Button("Analyze Text", variant="primary")

            t_html = gr.HTML()


    # Return all handles in a dict

        return {
        # root
        "demo": demo,

        # containers
        "landing": landing,
        "page_image": page_image,
        "page_video": page_video,
        "page_text": page_text,

        # theme toggle
        "btn_theme": btn_theme,

        # landing buttons
        "btn_go_image": btn_go_image,
        "btn_go_video": btn_go_video,
        "btn_go_text": btn_go_text,

        # back buttons
        "btn_back_from_img": btn_back_from_img,
        "btn_back_from_vid": btn_back_from_vid,
        "btn_back_from_txt": btn_back_from_txt,

        # image page (ALL the ones app.py uses)
        "img_input": img_input,
        "i_ckpt_path": i_ckpt_path,
        "i_dkl_ckpt_path": i_dkl_ckpt_path,
        # "i_inducing_path": i_inducing_path,
        "i_device": i_device,
        "i_threshold": i_threshold,
        "i_uq_thr_total": i_uq_thr_total,
        "i_uq_thr_frob": i_uq_thr_frob,
        "i_uq_thr_entropy": i_uq_thr_entropy,
        "i_gp_thr_var": i_gp_thr_var,
        "i_mc_samples": i_mc_samples,
        "i_mc_temp": i_mc_temp,
        "i_mc_thr_entropy": i_mc_thr_entropy,
        "i_mc_thr_knowledge": i_mc_thr_knowledge,
        "i_scaler_path": i_scaler_path,
        "i_combined_thr": i_combined_thr,
        "img_btn": img_btn,
        "img_gallery": img_gallery,
        "img_html": img_html,

        # video page
        "v_video_file": v_video_file,
        "v_model_kind": v_model_kind,
        "v_ckpt_path": v_ckpt_path,
        "v_config_file": v_config_file,
        "v_device": v_device,
        "v_threshold": v_threshold,
        "v_interval": v_interval,
        "v_motion_sens": v_motion_sens,
        "v_lm_jitter": v_lm_jitter,
        "v_entropy_top": v_entropy_top,
        "v_scene_thr": v_scene_thr,
        "v_sample_n": v_sample_n,
        "v_z_sigma": v_z_sigma,
        "v_process_btn": v_process_btn,
        "v_stats": v_stats,
        "v_uniform_g": v_uniform_g,
        "v_i_g": v_i_g,
        "v_m_g": v_m_g,
        "v_lm_g": v_lm_g,
        "v_fx_g": v_fx_g,
        "v_en_g": v_en_g,
        "v_sc_g": v_sc_g,
        "v_plot": v_plot,
        "v_anomaly_dd": v_anomaly_dd,
        "v_show_fr": v_show_fr,
        "v_report_html": v_report_html,
        "v_logs": v_logs,
        "v_out_dir": v_out_dir,
        "v_verdict_html": v_verdict_html,

        # text page
        "t_input": t_input,
        "t_ckpt_path": t_ckpt_path,
        "t_device": t_device,
        "t_threshold": t_threshold,
        "t_btn": t_btn,
        "t_html": t_html,
    }

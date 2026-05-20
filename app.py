import gradio as gr
from pipeline import run_pipeline
from database import get_summary

EMOJI = {
    'SAFE'   : '🟢 SAFE',
    'CAUTION': '🟡 CAUTION',
    'DANGER' : '🔴 DANGER'
}


def gradio_fn(image, conf_threshold):
    if image is None:
        return None, '', '', '', '', 'No image provided.'

    out = run_pipeline(image, conf=conf_threshold)

    return (
        out['annotated_image'],
        out['description'],
        EMOJI[out['danger_level']],
        out['advice'],
        f"Objects: {out['objects']}\nTotal: {out['count']}",
        get_summary()
    )


with gr.Blocks(title='Obstacle Detection + NLP') as demo:

    gr.Markdown('# 🚧 Obstacle Detection + NLP Description')
    gr.Markdown(
        'Upload a street or public space image. '
        'YOLOv8 detects obstacles and NLP generates '
        'a natural description with danger assessment.'
    )

    with gr.Row():
        with gr.Column(scale=1):
            inp_img    = gr.Image(label='Input Image', type='numpy')
            conf_slide = gr.Slider(0.2, 0.9, value=0.45, step=0.05,
                                   label='Confidence Threshold')
            run_btn    = gr.Button('Analyse Image ▶', variant='primary')

        with gr.Column(scale=1):
            out_img = gr.Image(label='Detected Obstacles')

    with gr.Row():
        out_desc   = gr.Textbox(label='Scene Description', lines=2)
        out_danger = gr.Textbox(label='Danger Level')

    with gr.Row():
        out_advice  = gr.Textbox(label='Advice')
        out_objects = gr.Textbox(label='Detected Objects', lines=2)

    gr.Markdown('### Session Log')
    out_log = gr.Textbox(label='Danger Summary (SQL)', lines=4)

    run_btn.click(
        fn      = gradio_fn,
        inputs  = [inp_img, conf_slide],
        outputs = [out_img, out_desc, out_danger,
                   out_advice, out_objects, out_log]
    )

if __name__ == '__main__':
    demo.launch()
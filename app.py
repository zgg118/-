from flask import Flask, render_template, request, jsonify, send_file
import torch, cv2, os, uuid, matplotlib.pyplot as plt

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
PLOT_FOLDER = 'static/plots'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)

# 加载 YOLOv5 模型
model = torch.hub.load('yolov5-master', 'custom', path='runs/train/bees_raw_yolov5m/weights/best.pt', source='local')

progress_dict = {}  # 视频处理进度

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            ext = os.path.splitext(file.filename)[1].lower()
            if ext in ['.mp4', '.avi', '.mov', '.mkv']:
                progress_dict[filename] = 0
                result_video, plot_path = process_video(filepath, filename)
                return render_template('result.html', is_video=True, result=result_video, plot=plot_path, filename=filename)
            else:
                result_img, count = process_image(filepath)
                return render_template('result.html', is_video=False, result=result_img, count=count)
    return render_template('index.html')

@app.route('/progress/<filename>')
def progress(filename):
    return jsonify(progress=progress_dict.get(filename, 0))

def process_image(img_path):
    results = model(img_path)
    result_img_path = os.path.join(RESULT_FOLDER, os.path.basename(img_path))
    results.save(save_dir=RESULT_FOLDER)
    count = len(results.xyxy[0])
    return result_img_path, count

def process_video(video_path, filename):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("无法打开视频文件")

    # 视频参数
    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 输出视频路径
    out_path = os.path.join(RESULT_FOLDER, filename)

    # 使用 mp4v 编码，兼容大部分浏览器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    counts = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        frame_count = len(results.xyxy[0])
        counts.append(frame_count)

        # 渲染检测框
        frame_result = results.render()[0]
        out.write(frame_result)
        frame_idx += 1

    # 确保视频写入完成
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # 绘制蜜蜂数量曲线
    plt.figure(figsize=(8,4))
    plt.plot(counts, label='蜜蜂数量', color='orange')
    plt.xlabel('帧数')
    plt.ylabel('蜜蜂数量')
    plt.title('蜜蜂数量变化曲线')
    plt.legend()
    plot_path = os.path.join(PLOT_FOLDER, filename.replace(os.path.splitext(filename)[1], '_plot.png'))
    plt.savefig(plot_path)
    plt.close()

    # 返回浏览器可访问路径
    result_video_url = out_path.replace("\\", "/")
    plot_url = plot_path.replace("\\", "/")
    return result_video_url, plot_url

if __name__ == '__main__':
    app.run(debug=True)

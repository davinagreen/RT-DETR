import torch, cv2
from pathlib import Path
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
from math import ceil
from train_faster_rcnn import get_model

# basic configuration
imgs_dir = Path("model_comparison")
model_path = Path("final configue/faster_rcnn_final.pth")
out_dir = Path("model_comparison_pred")
out_dir.mkdir(exist_ok=True)

# grid configuration, can be modified according to needs
make_grid = True                    # whether to generate a grid
grid_glob = "bees-*.jpg"            # select which prediction results to participate in the grid
grid_limit = 9                      # maximum number of images
grid_cols = 3                       # how many images per row
grid_cell_size = (512, 512)         # size of each image
grid_title = "Bees Predictions"     # top title
grid_output = Path("model_comparison_grid.jpg")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ['ants','bees','beetles','caterpillar','earthworms','earwigs',
           'grasshoppers','moths','slugs','snails','wasps','weevils']
transform = transforms.ToTensor()


def draw_predictions(image_bgr, boxes, labels, scores, score_thresh=0.5):
    vis = image_bgr.copy()
    for box, label, score in zip(boxes, labels, scores):
        if score < score_thresh:
            continue
        x1, y1, x2, y2 = box.int().tolist()
        cls = classes[label.item() - 1]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(
            vis,
            f"{cls} {score:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
    return vis


def build_grid(source_dir: Path):
    candidates = sorted(source_dir.glob(grid_glob))
    if grid_limit is not None:
        candidates = candidates[:grid_limit]
    if not candidates:
        print("No prediction images found to join, skipping grid.")
        return

    rows = ceil(len(candidates) / grid_cols)
    grid_img = Image.new(
        "RGB",
        (grid_cols * grid_cell_size[0], rows * grid_cell_size[1]),
        (20, 20, 20)
    )

    for idx, img_path in enumerate(candidates):
        with Image.open(img_path).convert("RGB") as im:
            im = im.resize(grid_cell_size, Image.Resampling.LANCZOS)
            x = (idx % grid_cols) * grid_cell_size[0]
            y = (idx // grid_cols) * grid_cell_size[1]
            grid_img.paste(im, (x, y))

    draw = ImageDraw.Draw(grid_img)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    banner_height = 55
    draw.rectangle([(0, 0), (grid_img.width, banner_height)], fill=(255, 0, 128))
    draw.text((15, 12), grid_title, fill="white", font=font)

    grid_img.save(grid_output, quality=95)
    print(f"Grid saved: {grid_output}")


model = get_model(num_classes=len(classes)+1)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device).eval()

with torch.no_grad():
    for img_path in imgs_dir.glob("*.jpg"):
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        tensor = transform(img).to(device)
        pred = model([tensor])[0]

        vis = draw_predictions(cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               pred["boxes"], pred["labels"], pred["scores"])
        cv2.imwrite(str(out_dir / img_path.name), vis)

if make_grid:
    build_grid(out_dir)
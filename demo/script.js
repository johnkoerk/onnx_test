const canvas = document.getElementById('graph');
const ctx = canvas.getContext('2d');
const predictionOutput = document.getElementById('prediction-output');
const resetBtn = document.getElementById('reset-btn');

const PADDING = 50;
const GRAPH_WIDTH = canvas.width - 2 * PADDING;
const GRAPH_HEIGHT = canvas.height - 2 * PADDING;

const X_MIN = 0;
const X_MAX = 1;
const Y_MIN = -1.5;
const Y_MAX = 1.5;

const NUM_SAMPLES = 100;
const CLASS_LABELS = ['Sine', 'Square', 'Sawtooth'];

const points = [];
let session = null;

// Load the ONNX model and catch any errors
async function loadModel() {
  try {
    session = await ort.InferenceSession.create('./onnx_model.onnx');
    console.log('ONNX model loaded');
  } catch (e) {
    console.error('Failed to load ONNX model:', e);
  }
}

// Convert input points to a 100-sample signal
function interpolatePoints() {
  const sorted = [...points].sort((a, b) => a.x - b.x);
  const output = new Float32Array(NUM_SAMPLES);

  for (let i = 0; i < NUM_SAMPLES; i++) {
    const t = i / (NUM_SAMPLES - 1);

    if (t <= sorted[0].x) {
      output[i] = sorted[0].y;
    } else if (t >= sorted[sorted.length - 1].x) {
      output[i] = sorted[sorted.length - 1].y;
    } else {
      // Linearly interpolate between the nearest two points
      let lo = 0;
      for (let j = 1; j < sorted.length; j++) {
        if (sorted[j].x >= t) {
          lo = j - 1;
          break;
        }
      }
      const hi = lo + 1;
      const frac = (t - sorted[lo].x) / (sorted[hi].x - sorted[lo].x);
      output[i] = sorted[lo].y + frac * (sorted[hi].y - sorted[lo].y);
    }
  }

  return output;
}

// Predict the wave type of the input signal
async function predict() {
  if (!session || points.length < 2) return;

  const inputArray = interpolatePoints();
  const inputTensor = new ort.Tensor('float32', inputArray, [1, NUM_SAMPLES]);
  
  // Input the signal to the model and get the output
  const results = await session.run({ input: inputTensor });
  const logits = results.output.data;

  // Get the index of the highest logit
  let maxIdx = 0;
  for (let i = 1; i < logits.length; i++) {
    if (logits[i] > logits[maxIdx]) maxIdx = i;
  }

  predictionOutput.value = CLASS_LABELS[maxIdx];
}

function xToPixel(x) {
  return PADDING + ((x - X_MIN) / (X_MAX - X_MIN)) * GRAPH_WIDTH;
}

function yToPixel(y) {
  return PADDING + GRAPH_HEIGHT - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * GRAPH_HEIGHT;
}

function pixelToX(px) {
  return X_MIN + ((px - PADDING) / GRAPH_WIDTH) * (X_MAX - X_MIN);
}

function pixelToY(py) {
  return Y_MIN + ((PADDING + GRAPH_HEIGHT - py) / GRAPH_HEIGHT) * (Y_MAX - Y_MIN);
}

function drawGrid() {
  ctx.strokeStyle = '#414868';
  ctx.lineWidth = 1;

  const xTicks = 6;
  const yTicks = 6;

  for (let i = 0; i <= xTicks; i++) {
    const x = PADDING + (i / xTicks) * GRAPH_WIDTH;
    ctx.beginPath();
    ctx.moveTo(x, PADDING);
    ctx.lineTo(x, canvas.height - PADDING);
    ctx.stroke();
  }

  for (let i = 0; i <= yTicks; i++) {
    const y = PADDING + (i / yTicks) * GRAPH_HEIGHT;
    ctx.beginPath();
    ctx.moveTo(PADDING, y);
    ctx.lineTo(canvas.width - PADDING, y);
    ctx.stroke();
  }
}

function drawAxes() {
  ctx.strokeStyle = '#7aa2f7';
  ctx.lineWidth = 2;

  ctx.beginPath();
  ctx.moveTo(PADDING, PADDING);
  ctx.lineTo(PADDING, canvas.height - PADDING);
  ctx.lineTo(canvas.width - PADDING, canvas.height - PADDING);
  ctx.stroke();

  ctx.fillStyle = '#a9b1d6';
  ctx.font = '12px sans-serif';
  ctx.fillText('t', canvas.width - PADDING + 4, canvas.height - PADDING + 4);
  ctx.fillText('y', PADDING - 20, PADDING - 4);
}

function drawPoints() {
  if (points.length === 0) return;

  ctx.strokeStyle = '#7aa2f7';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(xToPixel(points[0].x), yToPixel(points[0].y));
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(xToPixel(points[i].x), yToPixel(points[i].y));
  }
  ctx.stroke();

  ctx.fillStyle = '#7aa2f7';
  points.forEach(({ x, y }) => {
    ctx.beginPath();
    ctx.arc(xToPixel(x), yToPixel(y), 5, 0, Math.PI * 2);
    ctx.fill();
  });
}

function redraw() {
  ctx.fillStyle = '#16161e';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  drawGrid();
  drawAxes();
  drawPoints();
}

function addPoint(x, y) {
  const clampedX = Math.max(X_MIN, Math.min(X_MAX, x));
  const clampedY = Math.max(Y_MIN, Math.min(Y_MAX, y));
  points.push({ x: clampedX, y: clampedY });
  redraw();
  predict();
}

function reset() {
  points.length = 0;
  predictionOutput.value = '—';
  redraw();
}

canvas.addEventListener('click', (e) => {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const px = (e.clientX - rect.left) * scaleX;
  const py = (e.clientY - rect.top) * scaleY;

  if (px >= PADDING && px <= canvas.width - PADDING &&
      py >= PADDING && py <= canvas.height - PADDING) {
    addPoint(pixelToX(px), pixelToY(py));
  }
});

resetBtn.addEventListener('click', reset);

redraw();
loadModel();

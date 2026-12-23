/** Speaking and listening. The recording goes to our own server, never to a speech service. */

/** The interviewer cuts in after this long, as a real one would. */
export const LONG_ANSWER_MS = 150_000;
const SILENCE_ENDS_MS = 2_500;
const SPEECH_STARTS_MS = 200;
const MIN_LEVEL = 0.02;

/** Tells from the loudness of the microphone when someone starts and stops talking. */
export function createTurnDetector() {
  let floor = MIN_LEVEL / 2;
  let talking = false;
  let since: number | null = null;
  return (level: number, now: number): "start" | "end" | null => {
    const loud = level > Math.max(MIN_LEVEL, floor * 3);
    // Follow the room's noise slowly, and only while nobody talks.
    if (!talking && !loud) floor = floor * 0.95 + level * 0.05;
    if (loud === talking) {
      since = null;
      return null;
    }
    since ??= now;
    if (now - since < (talking ? SILENCE_ENDS_MS : SPEECH_STARTS_MS)) return null;
    talking = loud;
    since = null;
    return loud ? "start" : "end";
  };
}

export const canSpeak = () => typeof window !== "undefined" && "speechSynthesis" in window;
export const canRecord = () =>
  typeof window !== "undefined" &&
  !!navigator.mediaDevices?.getUserMedia &&
  "MediaRecorder" in window;

export function plainText(markdown: string): string {
  return markdown
    .replace(/```[\s\S]*?```/g, " (see the code on the screen) ")
    .replace(/[*_`#>]/g, "");
}

export function speak(text: string): Promise<void> {
  if (!canSpeak()) return Promise.resolve();
  speechSynthesis.cancel();
  return new Promise((resolve) => {
    const speech = new SpeechSynthesisUtterance(plainText(text));
    speech.lang = "en-US";
    // Without a voice installed some browsers never start and never say so.
    const silent = setTimeout(resolve, 3000);
    speech.onstart = () => clearTimeout(silent);
    speech.onend = speech.onerror = () => {
      clearTimeout(silent);
      resolve();
    };
    speechSynthesis.speak(speech);
  });
}

export function stopSpeaking(): void {
  if (canSpeak()) speechSynthesis.cancel();
}

export const openMicrophone = () =>
  // Echo cancellation keeps the interviewer's own voice out of the recording.
  navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true },
  });

export interface Recording {
  /** Everything recorded up to about a second ago, from the first word. */
  soFar: () => Blob;
  pause: () => void;
  resume: () => void;
  stop: () => Promise<Blob>;
}

export function record(microphone: MediaStream): Recording {
  const recorder = new MediaRecorder(microphone);
  const parts: Blob[] = [];
  recorder.ondataavailable = (event) => parts.push(event.data);
  recorder.start(1000);
  return {
    soFar: () => new Blob(parts, { type: recorder.mimeType }),
    pause: () => {
      if (recorder.state === "recording") recorder.pause();
    },
    resume: () => {
      if (recorder.state === "paused") recorder.resume();
    },
    stop: () =>
      new Promise((resolve) => {
        const finish = () => resolve(new Blob(parts, { type: recorder.mimeType }));
        if (recorder.state === "inactive") return finish();
        recorder.onstop = finish;
        recorder.stop();
      }),
  };
}

/** Calls back with the loudness of the microphone about 20 times a second. */
export function watchLevel(
  microphone: MediaStream,
  onLevel: (level: number, now: number) => void,
): () => void {
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  analyser.fftSize = 1024;
  context.createMediaStreamSource(microphone).connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  const timer = setInterval(() => {
    analyser.getFloatTimeDomainData(samples);
    const power = samples.reduce((sum, value) => sum + value * value, 0) / samples.length;
    onLevel(Math.sqrt(power), performance.now());
  }, 50);
  return () => {
    clearInterval(timer);
    void context.close();
  };
}

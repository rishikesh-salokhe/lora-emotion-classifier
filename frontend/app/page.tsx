"use client";
import { useState } from "react";

const EMOTION_COLORS: Record<string, string> = {
  joy: "bg-yellow-400",
  sadness: "bg-blue-400",
  anger: "bg-red-400",
  fear: "bg-purple-400",
  love: "bg-pink-400",
  surprise: "bg-orange-400",
};

const EMOTION_EMOJI: Record<string, string> = {
  joy: "😄",
  sadness: "😢",
  anger: "😠",
  fear: "😨",
  love: "❤️",
  surprise: "😲",
};

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Home() {
  const [text, setText] = useState("");
  const [result, setResult] = useState<{ label: string; scores: Record<string, number> } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const analyze = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setResult(null);
    setError("");
    try {
      const send = (code: string) =>
        fetch(`${API_URL}/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Access-Code": code },
          body: JSON.stringify({ text }),
        });
      let res = await send(localStorage.getItem("access_code") || "");
      if (res.status === 401) {
        const code = window.prompt("Enter the access code") || "";
        localStorage.setItem("access_code", code);
        res = await send(code);
      }
      const data = await res.json();
      if (!res.ok) {
        setError(res.status === 401 ? "Wrong access code." : typeof data.detail === "string" ? data.detail : "Could not analyze that text.");
      } else {
        setResult(data);
      }
    } catch (e) {
      setError("Could not reach the backend. It may be starting up; try again in a moment.");
    }
    setLoading(false);
  };

  return (
    <main className="min-h-screen bg-gray-950 text-white flex flex-col items-center justify-center p-8">
      <div className="w-full max-w-2xl">
        <h1 className="text-4xl font-bold mb-2 text-center">Emotion Analyzer</h1>
        <p className="text-gray-400 text-center mb-8">Powered by DistilBERT + LoRA · 6 Emotions</p>

        <textarea
          className="w-full h-40 bg-gray-800 rounded-xl p-4 text-white resize-none focus:outline-none focus:ring-2 focus:ring-blue-500"
          placeholder="Enter text to analyze..."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <button
          onClick={analyze}
          disabled={loading}
          className="mt-4 w-full py-3 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-600 rounded-xl font-semibold transition"
        >
          {loading ? "Analyzing..." : "Analyze Emotion"}
        </button>

        {error && <p className="mt-4 text-center text-red-400">{error}</p>}

        {result && (
          <div className="mt-6 space-y-4">
            <div className="text-center text-3xl font-bold">
              {EMOTION_EMOJI[result.label]} {result.label.charAt(0).toUpperCase() + result.label.slice(1)}
            </div>
            <div className="space-y-2">
              {Object.entries(result.scores)
                .sort((a, b) => b[1] - a[1])
                .filter(([, score]) => score >= 0.10)
                .map(([emotion, score]) => (
                  <div key={emotion}>
                    

                    
                    <div className="flex justify-between text-sm mb-1">
                      <span>{EMOTION_EMOJI[emotion]} {emotion}</span>
                      <span>{(score * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-800 rounded-full h-3">
                      <div
                        className={`h-3 rounded-full ${EMOTION_COLORS[emotion]}`}
                        style={{ width: `${score * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
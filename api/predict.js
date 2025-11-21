import { spawn } from "child_process";
import path from "path";

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Only POST requests are allowed" });
  }

  try {
    // Collect form data
    const {
      gender,
      race_ethnicity,
      parental_level_of_education,
      lunch,
      test_preparation_course,
      reading_score,
      writing_score,
    } = req.body;

    // Prepare the JSON payload for Python
    const payload = JSON.stringify({
      gender,
      race_ethnicity,
      parental_level_of_education,
      lunch,
      test_preparation_course,
      reading_score,
      writing_score,
    });

    const scriptPath = path.resolve("./ml/predict.py");
    const pythonProcess = spawn("python", [scriptPath]);

    let output = "";
    let errorOutput = "";

    // Send JSON to Python via stdin
    pythonProcess.stdin.write(payload);
    pythonProcess.stdin.end();

    pythonProcess.stdout.on("data", (data) => {
      output += data.toString();
    });

    pythonProcess.stderr.on("data", (data) => {
      errorOutput += data.toString();
    });

    pythonProcess.on("close", () => {
      if (errorOutput) {
        console.error("Python error:", errorOutput);
      }

      try {
        const result = JSON.parse(output);
        res.status(200).json(result);
      } catch (err) {
        res.status(500).json({
          error: "Failed to parse Python output",
          details: errorOutput || output,
        });
      }
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
}
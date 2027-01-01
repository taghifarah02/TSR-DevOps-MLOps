
import { useState } from 'react'
import './App.css'

interface PredictionResult {
  filename: string
  prediction: {
    class_id: number
    class_name: string
    confidence: number
  }
}

function App() {
  const [image, setImage] = useState<string | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleImageChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = event.target.files?.[0]

    if (selectedFile) {
      setFile(selectedFile)
      setImage(URL.createObjectURL(selectedFile))
      setResult(null)
      setError(null)
    }
  }

  const handlePredict = async () => {
    if (!file) return

    setLoading(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errorData = await response.json()
        throw new Error(errorData.detail || 'Prediction failed')
      }

      const data: PredictionResult = await response.json()
      setResult(data)
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Unable to connect to the API'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="header">
        <h1>Traffic Sign Recognition</h1>
        <p>AI-powered road sign classification</p>
      </header>

      <main className="container">
        <section className="upload-card">
          <h2>Upload a Traffic Sign Image</h2>
          <p>Select an image to identify the traffic sign.</p>

          <label htmlFor="image-upload" className="upload-area">
            <span className="upload-icon">📷</span>
            <span>Click to upload an image</span>
            <small>PNG or JPG</small>
          </label>

          <input
            id="image-upload"
            type="file"
            accept="image/png,image/jpeg"
            onChange={handleImageChange}
            hidden
          />

          {image && (
            <div className="preview">
              <h3>Image Preview</h3>
              <img src={image} alt="Traffic sign preview" />
              <p>{file?.name}</p>
            </div>
          )}

          <button
            className="predict-button"
            onClick={handlePredict}
            disabled={!file || loading}
          >
            {loading ? 'Analyzing image...' : 'Predict Traffic Sign'}
          </button>
        </section>

        <section className="result-card">
          <h2>Prediction Result</h2>
          <p>Recognition results from the CNN model.</p>

          {loading && (
            <div className="result-placeholder">
              <span>⏳</span>
              <p>Analyzing your image...</p>
            </div>
          )}

          {error && (
            <div className="result-placeholder">
              <span>⚠️</span>
              <p>{error}</p>
            </div>
          )}

	  
{result && (
  <div className="prediction-result">
    {result.prediction.confidence >= 70 ? (
      <>
        <span className="result-icon">🚦</span>
        <h3>{result.prediction.class_name}</h3>
        <p>Class ID: {result.prediction.class_id}</p>

        <h4>Confidence</h4>
        <div className="confidence-bar">
          <div
            className="confidence-fill"
            style={{ width: `${result.prediction.confidence}%` }}
          />
        </div>
        <strong>{result.prediction.confidence}%</strong>
      </>
    ) : (
      <div className="uncertain-result">
        <span className="result-icon">⚠️</span>
        <h3>Uncertain Prediction</h3>
        <p>
          The model is not sufficiently confident about this image.
        </p>
        <p>
          Please upload a clear image of a traffic sign.
        </p>
        <strong>
          Confidence: {result.prediction.confidence}%
        </strong>
      </div>
    )}
  </div>
)}


          {!loading && !error && !result && (
            <div className="result-placeholder">
              <span>🚦</span>
              <p>Waiting for an image...</p>
            </div>
          )}
        </section>
      </main>

      <footer>
        <p>Traffic Sign Recognition System | AI & MLOps Project</p>
      </footer>
    </div>
  )
}

export default App

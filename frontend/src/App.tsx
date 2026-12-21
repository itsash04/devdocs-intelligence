
import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

type ApiState = 'checking' | 'online' | 'offline'
type RetrievalMethod = 'hybrid' | 'bm25' | 'semantic'

interface Citation {
  number: number
  chunk_id: string
  source: string
  title: string
  url: string
  cited: boolean
}

interface AnswerResponse {
  question: string
  method: RetrievalMethod
  model: string
  answer: string
  retrieved_count: number
  citations: Citation[]
  citation_warning: string | null
}

const methodLabels: Record<RetrievalMethod, string> = {
  hybrid: 'Hybrid RRF',
  bm25: 'BM25 Keyword Search',
  semantic: 'FAISS Semantic Search',
}

function App() {
  const [apiState, setApiState] = useState<ApiState>('checking')
  const [checkedAt, setCheckedAt] = useState('')
  const [method, setMethod] = useState<RetrievalMethod>('hybrid')
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<AnswerResponse | null>(null)
  const [error, setError] = useState('')

  const checkBackend = useCallback(async () => {
    setApiState('checking')

    try {
      const result = await fetch(`${API_URL}/health`)

      if (!result.ok) {
        throw new Error('Backend unavailable')
      }

      const data = await result.json()

      setApiState(data.status === 'healthy' ? 'online' : 'offline')
    } catch {
      setApiState('offline')
    } finally {
      setCheckedAt(
        new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
        }),
      )
    }
  }, [])

  useEffect(() => {
    void checkBackend()
  }, [checkBackend])

  async function handleSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const trimmedQuestion = question.trim()

    if (trimmedQuestion.length < 3) return

    setLoading(true)
    setError('')
    setResponse(null)

    try {
      const result = await fetch(`${API_URL}/answer`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: trimmedQuestion,
          method,
          top_k: 5,
        }),
      })

      const data = await result.json()

      if (!result.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : 'Unable to retrieve documentation.',
        )
      }

      setResponse(data as AnswerResponse)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Something went wrong while searching.',
      )
    } finally {
      setLoading(false)
    }
  }

  const scoreLabel =
    method === 'hybrid'
      ? 'RRF score'
      : method === 'bm25'
        ? 'BM25 score'
        : 'Cosine similarity'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">D</div>
          <div>
            <div className="brand-name">DevDocs Intelligence</div>
            <div className="brand-caption">
              TECHNICAL KNOWLEDGE WORKSPACE
            </div>
          </div>
        </div>

        <div className="topbar-right">
          <span className="environment-label">LOCAL ENVIRONMENT</span>

          <span className={`connection-pill ${apiState}`}>
            <span className="status-dot" />
            {apiState === 'online'
              ? 'API connected'
              : apiState === 'checking'
                ? 'Checking API'
                : 'API offline'}
          </span>
        </div>
      </header>

      <main className="workspace">
        <section className="main-column">
          <div className="page-intro">
            <div className="eyebrow">
              YOUR DOCUMENTATION ASSISTANT
            </div>

            <h1>
              Understand technical docs.
              <br />
              Get answers with evidence.
            </h1>

            <p>
              Search technical documentation and discover relevant
              passages using keyword and semantic retrieval.
            </p>
          </div>

          <section className="question-card">
            <div className="card-heading">
              <div>
                <div className="section-kicker">NEW QUERY</div>
                <h2>What would you like to know?</h2>
              </div>

              <span className="step-tag">STEP 01</span>
            </div>

            <form onSubmit={handleSearch}>
              <label className="field-label" htmlFor="method">
                RETRIEVAL STRATEGY
              </label>

              <select
                id="method"
                value={method}
                onChange={(event) =>
                  setMethod(event.target.value as RetrievalMethod)
                }
              >
                <option value="hybrid">Hybrid RRF</option>
                <option value="bm25">BM25 Keyword Search</option>
                <option value="semantic">FAISS Semantic Search</option>
              </select>

              <label className="field-label question-label" htmlFor="question">
                YOUR QUESTION
              </label>

              <textarea
                id="question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="e.g. How do I define a GET endpoint in FastAPI?"
                rows={5}
                required
                minLength={3}
                maxLength={1000}
              />

              <div className="query-footer">
                <span>
                  Retrieves up to five evidence passages from indexed docs.
                </span>

                <button
                  className="ask-button"
                  type="submit"
                  disabled={loading || apiState !== 'online' || question.trim().length < 3}
                >
                  {loading ? 'Searching...' : 'Search documents →'}
                </button>
              </div>
            </form>
          </section>

          {error && (
            <section className="error-message">
              <strong>Search failed</strong>
              <p>{error}</p>
            </section>
          )}


          {response && (
            <section className="retrieval-results">
              <div className="section-heading">
                <div>
                  <div className="section-kicker">AI-GENERATED RESPONSE</div>
                  <h2>Your answer</h2>
                </div>

                <span className="small-count">
                  {response.retrieved_count} PASSAGES
                </span>
              </div>

              <p className="results-query">
                "{response.question}"
              </p>

              <div className="results-method">
                {methodLabels[response.method]} · {response.model}
              </div>

              <article className="answer-card">
                <ReactMarkdown>{response.answer}</ReactMarkdown>
              </article>

              {response.citation_warning && (
                <div className="error-message">
                  <strong>Citation warning</strong>
                  <p>{response.citation_warning}</p>
                </div>
              )}

              <div className="citation-section">
                <div className="section-kicker">SOURCES AND REFERENCES</div>
                <h2>Retrieved documentation</h2>

                <div className="citation-list">
                  {response.citations.map((citation) => (
                    <article
                      className="citation-card"
                      key={citation.chunk_id}
                    >
                      <div className="citation-heading">
                        <span className="citation-number">
                          [{citation.number}]
                        </span>

                        <span className="citation-source">
                          {citation.source}
                        </span>

                        <span
                          className={
                            citation.cited
                              ? 'citation-used'
                              : 'citation-retrieved'
                          }
                        >
                          {citation.cited
                            ? 'Cited in answer'
                            : 'Retrieved context'}
                        </span>
                      </div>

                      <h3>{citation.title}</h3>

                      <div className="citation-footer">
                        <span className="chunk-id">
                          {citation.chunk_id}
                        </span>

                        <a
                          href={citation.url}
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          Open documentation ↗
                        </a>
                      </div>
                    </article>
                  ))}
                </div>
              </div>
            </section>
          )}


          <section className="sources-section">
            <div className="section-heading">
              <div>
                <div className="section-kicker">KNOWLEDGE BASE</div>
                <h2>Indexed documentation sources</h2>
              </div>
              <span className="small-count">03 SOURCES</span>
            </div>

            <div className="source-grid">
              <div className="source-card">
                <div className="source-icon fastapi-icon">F</div>
                <div>
                  <h3>FastAPI</h3>
                  <p>11 indexed chunks</p>
                </div>
              </div>

              <div className="source-card">
                <div className="source-icon postgres-icon">P</div>
                <div>
                  <h3>PostgreSQL</h3>
                  <p>5 indexed chunks</p>
                </div>
              </div>

              <div className="source-card">
                <div className="source-icon docker-icon">D</div>
                <div>
                  <h3>Docker</h3>
                  <p>16 indexed chunks</p>
                </div>
              </div>
            </div>
          </section>
        </section>

        <aside className="side-column">
          <section className="status-card">
            <div className="section-kicker">SYSTEM STATUS</div>
            <h2>Application services</h2>

            <div className="service-row">
              <div>
                <strong>React frontend</strong>
                <span>Vite development server</span>
              </div>
              <span className="service-online">Running</span>
            </div>

            <div className="service-row">
              <div>
                <strong>FastAPI backend</strong>
                <span>localhost:8000</span>
              </div>
              <span className={`service-${apiState}`}>
                {apiState === 'online'
                  ? 'Healthy'
                  : apiState === 'checking'
                    ? 'Checking'
                    : 'Offline'}
              </span>
            </div>

            <button
              className="refresh-button"
              onClick={() => void checkBackend()}
              disabled={apiState === 'checking'}
            >
              ↻ &nbsp; Test backend connection
            </button>

            {checkedAt && (
              <p className="checked-time">
                Last checked at {checkedAt}
              </p>
            )}
          </section>

          <section className="progress-card">
            <div className="section-kicker">BUILD ROADMAP</div>
            <h2>Project progress</h2>

            <div className="progress-item completed">
              <span className="progress-marker">✓</span>
              <div>
                <strong>Development environment</strong>
                <p>Python, Node.js and VS Code</p>
              </div>
            </div>

            <div className="progress-item completed">
              <span className="progress-marker">✓</span>
              <div>
                <strong>Frontend and backend</strong>
                <p>React + FastAPI connected</p>
              </div>
            </div>

            <div className="progress-item completed">
              <span className="progress-marker">✓</span>
              <div>
                <strong>Document ingestion</strong>
                <p>32 indexed chunks</p>
              </div>
            </div>

            <div className="progress-item completed">
              <span className="progress-marker">✓</span>
              <div>
                <strong>Retrieval and evaluation</strong>
                <p>BM25, FAISS and Hybrid RRF</p>
              </div>
            </div>

            <div className="progress-item">
              <span className="progress-marker">5</span>
              <div>
                <strong>Answer generation</strong>
                <p>Local LLM and cited answers</p>
              </div>
            </div>
          </section>

          <div className="version-note">
            <span>DEVDOCS INTELLIGENCE</span>
            <span>VERSION 0.2.0</span>
          </div>
        </aside>
      </main>
    </div>
  )
}

export default App

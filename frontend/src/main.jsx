import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import mark from '../../assets/mark.svg'
import plate from '../../assets/plate-study.svg'
import './style.css'

const unsupported = 'unsupported'
const metrics = [
  ['energy_kcal', 'Energi', 'kkal'],
  ['protein_g', 'Protein', 'g'],
  ['carbohydrate_g', 'Karbohidrat', 'g'],
  ['fat_g', 'Lemak', 'g'],
]
const decimal = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 1 })
const nutrientNumber = new Intl.NumberFormat('id-ID', { minimumFractionDigits: 1, maximumFractionDigits: 1 })

async function api(path, request) {
  const response = await fetch('/api/' + path, request)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Periksa kembali isian dan coba lagi.')
  }
  return response.json()
}

function UploadIcon() {
  return (
    <svg className="upload-icon" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <path d="M12 15V3m-4 4 4-4 4 4M4 15v5h16v-5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function PhotoPanel({ available, onChoose, photo, predictions, loading, error }) {
  const [url, setUrl] = useState('')
  const [dragging, setDragging] = useState(false)
  const canUpload = available === true

  useEffect(() => {
    if (!photo) {
      setUrl('')
      return
    }
    const objectUrl = URL.createObjectURL(photo)
    setUrl(objectUrl)
    return () => URL.revokeObjectURL(objectUrl)
  }, [photo])

  function drop(event) {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files[0]
    if (canUpload && file) onChoose(file)
  }

  return (
    <section className="panel" aria-labelledby="photo-title">
      <h2 id="photo-title">Foto makanan</h2>
      <p className="description">Pilih foto dengan satu jenis hidangan yang terlihat jelas.</p>
      <div
        className={`upload-area ${url ? 'has-photo' : ''} ${dragging ? 'dragging' : ''}`}
        onDragOver={(event) => { event.preventDefault(); if (canUpload) setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={drop}
      >
        {url ? <img className="photo" src={url} alt="Foto makanan yang dipilih" /> : <img className="plate" src={plate} alt="" />}
        <label className="file-button">
          <input type="file" accept="image/jpeg,image/png" disabled={!canUpload} onChange={(event) => {
            const file = event.currentTarget.files[0]
            if (file) onChoose(file)
            event.currentTarget.value = ''
          }} />
          <UploadIcon />
          {url ? 'Ganti foto' : 'Pilih foto'}
        </label>
        {!url && <span className="upload-hint">JPG atau PNG · Maks. 10 MB</span>}
      </div>
      <div className="prediction-status" aria-live="polite">
        {available === false && <p className="message">Model foto belum tersedia. Pilih makanan secara manual.</p>}
        {loading && <p className="message loading">Porsio sedang mengenali makanan…</p>}
        {error && <p className="message error" role="alert">{error}</p>}
        {predictions.length > 0 && (
          <div className="prediction">
            <div className="prediction-heading"><span>Prediksi utama</span><strong>{predictions[0].label}</strong></div>
            <details>
              <summary>Lihat skor prediksi</summary>
              {predictions.map(({ label, score }) => (
                <div className="score" key={label}>
                  <div><span>{label}</span><span>{nutrientNumber.format(score * 100)}%</span></div>
                  <progress max="1" value={score} aria-label={label} />
                </div>
              ))}
            </details>
          </div>
        )}
      </div>
    </section>
  )
}

function WeightInput({ id, label, ...props }) {
  return (
    <label htmlFor={id} className="field">
      <span>{label}</span>
      <input id={id} type="number" inputMode="decimal" min="1" max="10000" step="any" required {...props} />
    </label>
  )
}

function RegularInputs({ options }) {
  const [referenceId, setReferenceId] = useState(options[0]?.reference_id ?? '')
  const [portionId, setPortionId] = useState('')
  const reference = options.find((row) => row.reference_id === referenceId)
  if (!reference) return <p className="message">Referensi gizi kategori ini belum tersedia.</p>

  const portion = reference.portions.find((row) => row.portion_id === portionId)
  return (
    <>
      <label className="field">
        <span>Jenis olahan</span>
        <select name="reference" value={referenceId} onChange={(event) => {
          setReferenceId(event.target.value)
          setPortionId('')
        }}>
          {options.map((row) => <option key={row.reference_id} value={row.reference_id}>{row.food_name}</option>)}
        </select>
      </label>
      <p className="field-note">{reference.mapping_note}</p>
      {reference.portions.length > 0 && <label className="field">
        <span>Cara menentukan porsi</span>
        <select name="portion" value={portionId} onChange={(event) => setPortionId(event.target.value)}>
          <option value="">Berat matang (gram)</option>
          {reference.portions.map((row) => <option key={row.portion_id} value={row.portion_id}>{row.unit_label}</option>)}
        </select>
      </label>}
      {portion ? (
        <>
          <WeightInput key={portionId} id="count" label="Jumlah satuan" name="count" min="0.1" max="100" defaultValue="1" />
          <p className="field-note">{portion.note}</p>
        </>
      ) : <WeightInput key={referenceId} id="grams" label="Berat bagian yang dimakan (g)" name="grams" defaultValue="100" />}
      <label className="checkbox"><input key={referenceId} type="checkbox" required /> Jenis olahan ini sesuai dengan makanan saya.</label>
    </>
  )
}

function PadangInputs({ components }) {
  const [selected, setSelected] = useState({})
  const selectedIds = components.filter((row) => selected[row.reference_id]).map((row) => row.reference_id)

  return (
    <fieldset>
      <legend>Komponen nasi Padang</legend>
      <p className="field-note">Pilih nasi dan minimal satu lauk atau sayur. Masukkan berat matang bagian yang dimakan.</p>
      {components.map(({ reference_id: id, food_name: name }) => (
        <div key={id} className="component">
          <label className="checkbox">
            <input type="checkbox" checked={Boolean(selected[id])} onChange={(event) =>
              setSelected({ ...selected, [id]: event.target.checked })} />
            {name}
          </label>
          {selected[id] && <WeightInput id={id} name={`weight-${id}`} label={`Berat ${name} (g)`} />}
        </div>
      ))}
      {selected.AP001 && selectedIds.length > 1 &&
        <label className="checkbox"><input key={selectedIds.join()} type="checkbox" required /> Komponen dan berat sudah sesuai.</label>}
    </fieldset>
  )
}

function NutritionPanel({ catalog, category, setCategory, onSubmit, clearResult, loading, error }) {
  const categoryData = catalog?.categories.find((row) => row.label === category)
  const isPadang = category === 'Nasi Padang'
  const showSubmit = isPadang || categoryData?.references.length > 0

  function submit(event) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    if (isPadang) {
      const weights = Object.fromEntries([...fields].filter(([key]) => key.startsWith('weight-'))
        .map(([key, value]) => [key.slice(7), Number(value)]))
      onSubmit({ mode: 'padang', weights })
    } else if (fields.get('portion')) {
      onSubmit({ mode: 'portion', reference_id: fields.get('reference'), portion_id: fields.get('portion'), count: Number(fields.get('count')) })
    } else {
      onSubmit({ mode: 'weight', reference_id: fields.get('reference'), grams: Number(fields.get('grams')) })
    }
  }

  return (
    <section className="panel" aria-labelledby="portion-title">
      <h2 id="portion-title">Makanan dan porsi</h2>
      <p className="description">Konfirmasi hasil foto atau pilih makanan secara manual.</p>
      <form onSubmit={submit} onChange={clearResult}>
        <label className="field">
          <span>Kategori makanan</span>
          <select name="category" value={category} onChange={(event) => setCategory(event.target.value)} disabled={!catalog}>
            <option value="">Pilih kategori</option>
            {catalog?.categories.map(({ label }) => <option key={label}>{label}</option>)}
            <option value={unsupported}>Makanan di luar daftar</option>
          </select>
        </label>
        {category === unsupported && <p className="message">Estimasi belum tersedia untuk makanan di luar daftar.</p>}
        {isPadang ? <PadangInputs components={catalog.padang_components} /> :
          categoryData && <RegularInputs key={category} options={categoryData.references} />}
        <button className="primary" type="submit" disabled={!showSubmit || loading}>
          {loading ? 'Menghitung…' : 'Hitung estimasi gizi'}
          <span aria-hidden="true">→</span>
        </button>
        {error && <p className="message error" role="alert">{error}</p>}
      </form>
    </section>
  )
}

function Results({ result }) {
  return (
    <section className="results" aria-labelledby="results-title" aria-live="polite">
      <div className="results-heading">
        <h2 id="results-title">Ringkasan gizi</h2>
        <p>{result ? `${result.food_name} · ${decimal.format(result.grams)} g` : 'Hasil tampil setelah kamu menghitung porsi.'}</p>
      </div>
      <div className="metrics">
        {metrics.map(([key, label, unit]) => (
          <div key={key} className="metric">
            <span>{label}</span>
            <div><strong>{result ? nutrientNumber.format(result.nutrients[key]) : '–'}</strong><small>{unit}</small></div>
          </div>
        ))}
      </div>
      {result && <details className="sources">
        <summary>Rincian dan sumber data</summary>
        {result.components && <ul>
          {result.components.map((row) => <li key={row.food_name}>
            {row.food_name} · {decimal.format(row.grams)} g · {nutrientNumber.format(row.energy_kcal)} kkal
          </li>)}
        </ul>}
        <ul>{result.sources.map((row) => <li key={row.reference_id}>{row.food_name} — {row.source} ({row.source_locator})</li>)}</ul>
      </details>}
    </section>
  )
}

function App() {
  const [catalog, setCatalog] = useState(null)
  const [catalogError, setCatalogError] = useState(false)
  const [category, setCategory] = useState('')
  const [photo, setPhoto] = useState(null)
  const [predictions, setPredictions] = useState([])
  const [photoLoading, setPhotoLoading] = useState(false)
  const [photoError, setPhotoError] = useState('')
  const [result, setResult] = useState(null)
  const [nutritionLoading, setNutritionLoading] = useState(false)
  const [nutritionError, setNutritionError] = useState('')
  const predictionRequest = useRef(null)
  const nutritionRequest = useRef(null)
  const categoryRevision = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    api('catalog', { signal: controller.signal }).then(setCatalog).catch(() => {
      if (!controller.signal.aborted) setCatalogError(true)
    })
    return () => {
      controller.abort()
      predictionRequest.current?.abort()
      nutritionRequest.current?.abort()
    }
  }, [])

  function clearResult() {
    nutritionRequest.current?.abort()
    setNutritionLoading(false)
    setNutritionError('')
    setResult(null)
  }

  async function choosePhoto(file) {
    predictionRequest.current?.abort()
    setPhoto(null)
    setPredictions([])
    setPhotoLoading(false)
    setPhotoError('')
    if (file.size > 10 * 1024 * 1024) {
      setPhotoError('Ukuran foto maksimal 10 MB.')
      return
    }
    if (!/\.(jpe?g|png)$/i.test(file.name)) {
      setPhotoError('Unggah foto dengan format JPG atau PNG.')
      return
    }
    clearResult()
    const controller = new AbortController()
    const revision = categoryRevision.current
    predictionRequest.current = controller
    setPhoto(file)
    setPhotoLoading(true)
    const body = new FormData()
    body.set('photo', file)
    try {
      const data = await api('predict', { method: 'POST', body, signal: controller.signal })
      if (controller.signal.aborted) return
      setPredictions(data.predictions)
      if (revision === categoryRevision.current) {
        clearResult()
        setCategory(data.predictions[0].label)
      }
    } catch (error) {
      if (!controller.signal.aborted) setPhotoError(error.message)
    } finally {
      if (!controller.signal.aborted) setPhotoLoading(false)
    }
  }

  async function calculate(payload) {
    clearResult()
    const controller = new AbortController()
    nutritionRequest.current = controller
    setNutritionLoading(true)
    try {
      const data = await api('nutrition', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      })
      if (!controller.signal.aborted) setResult(data)
    } catch (error) {
      if (!controller.signal.aborted) setNutritionError(error.message)
    } finally {
      if (!controller.signal.aborted) setNutritionLoading(false)
    }
  }

  function updateCategory(value) {
    categoryRevision.current += 1
    setCategory(value)
  }

  return (
    <div className="site">
      <header className="site-header">
        <a className="brand" href="/" aria-label="Porsio, halaman utama"><img src={mark} alt="" />porsio<span>.</span></a>
        <a href="#results-title">Ringkasan gizi <span aria-hidden="true">↘</span></a>
      </header>
      <main>
        <section className="intro">
          <h1>Kenali makanannya.<br /><em>Perkirakan gizinya.</em></h1>
          <p>Unggah foto makanan, konfirmasi jenisnya, lalu masukkan porsi untuk melihat estimasi energi dan zat gizi.</p>
        </section>
        {catalogError && <p className="message error" role="alert">Porsio belum terhubung ke server. Muat ulang halaman untuk mencoba lagi.</p>}
        <div className="workspace">
          <PhotoPanel available={catalog?.photo_available} onChoose={choosePhoto} photo={photo}
            predictions={predictions} loading={photoLoading} error={photoError} />
          <NutritionPanel catalog={catalog} category={category} setCategory={updateCategory}
            onSubmit={calculate} clearResult={clearResult} loading={nutritionLoading} error={nutritionError} />
        </div>
        <Results result={result} />
      </main>
      <footer>Estimasi mengikuti jenis olahan dan berat porsi yang kamu masukkan.</footer>
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)

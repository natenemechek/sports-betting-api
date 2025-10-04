// frontend/sports-betting-ui/src/App.js
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    axios.get('http://localhost:8000/predict/nfl/week/5')
      .then(response => {
        setPredictions(response.data);
        setLoading(false);
      })
      .catch(err => {
        setError('Failed to fetch predictions');
        setLoading(false);
      });
  }, []);

  if (loading) return <div>Loading...</div>;
  if (error) return <div>{error}</div>;

  return (
    <div className="App">
      <h1>NFL Week 5 2025 ATS Predictions</h1>
      <table>
        <thead>
          <tr>
            <th>Week</th>
            <th>Team</th>
            <th>Opponent</th>
            <th>Spread</th>
            <th>ATS Probability</th>
            <th>ATS Pick</th>
          </tr>
        </thead>
        <tbody>
          {predictions.map((pred, index) => (
            <tr key={index}>
              <td>{pred.Week}</td>
              <td>{pred.Team}</td>
              <td>{pred.Opp}</td>
              <td>{pred.Spread}</td>
              <td>{(pred.ATS_Prob * 100).toFixed(2)}%</td>
              <td>{pred.ATS_Pick}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default App;
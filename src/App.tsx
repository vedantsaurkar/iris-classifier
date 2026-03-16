/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useMemo, useEffect } from 'react';
import { 
  ScatterChart, 
  Scatter, 
  XAxis, 
  YAxis, 
  ZAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  Cell,
  Legend
} from 'recharts';
import { 
  Settings, 
  Database, 
  Activity, 
  Info, 
  ChevronRight, 
  Sliders,
  Target,
  BarChart3
} from 'lucide-react';
import KNN from 'ml-knn';
import { IRIS_DATA, SPECIES_MAP, REVERSE_SPECIES_MAP, IrisData } from './data/iris';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

const FEATURES = [
  { id: 'sepalLength', label: 'Sepal Length' },
  { id: 'sepalWidth', label: 'Sepal Width' },
  { id: 'petalLength', label: 'Petal Length' },
  { id: 'petalWidth', label: 'Petal Width' },
] as const;

type FeatureKey = typeof FEATURES[number]['id'];

export default function App() {
  // State for k-NN
  const [k, setK] = useState(3);
  const [featureX, setFeatureX] = useState<FeatureKey>('sepalLength');
  const [featureY, setFeatureY] = useState<FeatureKey>('petalWidth');
  
  // State for custom prediction
  const [customInput, setCustomInput] = useState({
    sepalLength: 5.1,
    sepalWidth: 3.5,
    petalLength: 1.4,
    petalWidth: 0.2,
  });

  // Train KNN model
  const knn = useMemo(() => {
    const trainingData = IRIS_DATA.map(d => [
      d.sepalLength,
      d.sepalWidth,
      d.petalLength,
      d.petalWidth
    ]);
    const labels = IRIS_DATA.map(d => SPECIES_MAP[d.species]);
    return new KNN(trainingData, labels, { k });
  }, [k]);

  // Prediction for custom input
  const predictionResult = useMemo(() => {
    const input = [
      customInput.sepalLength,
      customInput.sepalWidth,
      customInput.petalLength,
      customInput.petalWidth
    ];
    const predictedClass = knn.predict(input);
    
    // Simple probability estimation (not natively in ml-knn easily, but we can mock or estimate)
    // For now, let's just show the class.
    return REVERSE_SPECIES_MAP[predictedClass];
  }, [knn, customInput]);

  // Prepare chart data
  const chartData = useMemo(() => {
    return IRIS_DATA.map(d => ({
      x: d[featureX],
      y: d[featureY],
      species: d.species,
      fill: d.species === 'setosa' ? '#10b981' : d.species === 'versicolor' ? '#3b82f6' : '#8b5cf6'
    }));
  }, [featureX, featureY]);

  // Generate decision boundary points (grid)
  const boundaryData = useMemo(() => {
    const xMin = Math.min(...IRIS_DATA.map(d => d[featureX])) - 0.5;
    const xMax = Math.max(...IRIS_DATA.map(d => d[featureX])) + 0.5;
    const yMin = Math.min(...IRIS_DATA.map(d => d[featureY])) - 0.5;
    const yMax = Math.max(...IRIS_DATA.map(d => d[featureY])) + 0.5;

    const steps = 20;
    const xStep = (xMax - xMin) / steps;
    const yStep = (yMax - yMin) / steps;

    const points = [];
    for (let i = 0; i <= steps; i++) {
      for (let j = 0; j <= steps; j++) {
        const x = xMin + i * xStep;
        const y = yMin + j * yStep;
        
        // To predict, we need all 4 features. We use means for the ones not selected.
        const input = [0, 0, 0, 0];
        const featureIndices = {
          sepalLength: 0,
          sepalWidth: 1,
          petalLength: 2,
          petalWidth: 3
        };
        
        // Use custom input values for features not being plotted to show "slice"
        input[0] = customInput.sepalLength;
        input[1] = customInput.sepalWidth;
        input[2] = customInput.petalLength;
        input[3] = customInput.petalWidth;
        
        // Override with grid values
        input[featureIndices[featureX]] = x;
        input[featureIndices[featureY]] = y;

        const pred = knn.predict(input);
        points.push({
          x,
          y,
          species: REVERSE_SPECIES_MAP[pred],
          fill: REVERSE_SPECIES_MAP[pred] === 'setosa' ? '#10b98122' : REVERSE_SPECIES_MAP[pred] === 'versicolor' ? '#3b82f622' : '#8b5cf622'
        });
      }
    }
    return points;
  }, [knn, featureX, featureY, customInput]);

  const handleInputChange = (key: keyof typeof customInput, val: string) => {
    const num = parseFloat(val);
    if (!isNaN(num)) {
      setCustomInput(prev => ({ ...prev, [key]: num }));
    }
  };

  return (
    <div className="flex h-screen bg-[#F0F2F6] font-sans text-[#262730] overflow-hidden">
      {/* Sidebar */}
      <aside className="w-80 bg-[#F0F2F6] border-r border-[#E6EAF1] p-6 overflow-y-auto flex flex-col gap-8">
        <div className="flex items-center gap-2 mb-4">
          <Activity className="w-6 h-6 text-[#FF4B4B]" />
          <h1 className="text-xl font-bold tracking-tight">Iris Classifier</h1>
        </div>

        {/* Model Parameters */}
        <section>
          <div className="flex items-center gap-2 mb-4 text-sm font-semibold uppercase tracking-wider text-[#555]">
            <Settings className="w-4 h-4" />
            Parameters
          </div>
          <div className="space-y-6">
            <div>
              <label className="block text-sm mb-2">Number of Neighbors (k)</label>
              <input 
                type="range" 
                min="1" 
                max="20" 
                value={k} 
                onChange={(e) => setK(parseInt(e.target.value))}
                className="w-full h-1 bg-[#D1D5DB] rounded-lg appearance-none cursor-pointer accent-[#FF4B4B]"
              />
              <div className="flex justify-between text-xs text-[#666] mt-1">
                <span>1</span>
                <span className="font-bold text-[#FF4B4B]">{k}</span>
                <span>20</span>
              </div>
            </div>

            <div>
              <label className="block text-sm mb-2">X-Axis Feature</label>
              <select 
                value={featureX}
                onChange={(e) => setFeatureX(e.target.value as FeatureKey)}
                className="w-full p-2 bg-white border border-[#D1D5DB] rounded-md text-sm outline-none focus:ring-1 focus:ring-[#FF4B4B]"
              >
                {FEATURES.map(f => <option key={f.id} value={f.id}>{f.label}</option>)}
              </select>
            </div>

            <div>
              <label className="block text-sm mb-2">Y-Axis Feature</label>
              <select 
                value={featureY}
                onChange={(e) => setFeatureY(e.target.value as FeatureKey)}
                className="w-full p-2 bg-white border border-[#D1D5DB] rounded-md text-sm outline-none focus:ring-1 focus:ring-[#FF4B4B]"
              >
                {FEATURES.map(f => <option key={f.id} value={f.id}>{f.label}</option>)}
              </select>
            </div>
          </div>
        </section>

        {/* Custom Prediction */}
        <section>
          <div className="flex items-center gap-2 mb-4 text-sm font-semibold uppercase tracking-wider text-[#555]">
            <Sliders className="w-4 h-4" />
            Custom Input
          </div>
          <div className="grid grid-cols-2 gap-4">
            {FEATURES.map(f => (
              <div key={f.id}>
                <label className="block text-[10px] uppercase font-bold text-[#888] mb-1">{f.label}</label>
                <input 
                  type="number" 
                  step="0.1"
                  value={customInput[f.id as keyof typeof customInput]}
                  onChange={(e) => handleInputChange(f.id as keyof typeof customInput, e.target.value)}
                  className="w-full p-2 bg-white border border-[#D1D5DB] rounded-md text-sm outline-none focus:ring-1 focus:ring-[#FF4B4B]"
                />
              </div>
            ))}
          </div>
        </section>

        <div className="mt-auto pt-6 border-t border-[#E6EAF1]">
          <div className="flex items-center gap-2 text-xs text-[#888]">
            <Info className="w-3 h-3" />
            <span>Built with React & ml-knn</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 bg-white p-8 overflow-y-auto">
        <div className="max-w-5xl mx-auto space-y-8">
          <header>
            <h2 className="text-3xl font-bold mb-2">Iris Species Classification</h2>
            <p className="text-[#555] max-w-2xl">
              Explore the Iris dataset and see how a k-Nearest Neighbors algorithm classifies flowers based on their dimensions. 
              Adjust the sliders in the sidebar to see the decision boundaries change in real-time.
            </p>
          </header>

          {/* Prediction Result Card */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="col-span-1 md:col-span-2 bg-[#F8F9FB] rounded-2xl p-6 border border-[#E6EAF1] shadow-sm">
              <div className="flex items-center justify-between mb-6">
                <div className="flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-[#FF4B4B]" />
                  <h3 className="font-bold">Decision Boundaries</h3>
                </div>
                <div className="flex gap-4 text-xs">
                  <div className="flex items-center gap-1.5">
                    <div className="w-3 h-3 rounded-full bg-[#10b981]" />
                    <span>Setosa</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <div className="w-3 h-3 rounded-full bg-[#3b82f6]" />
                    <span>Versicolor</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <div className="w-3 h-3 rounded-full bg-[#8b5cf6]" />
                    <span>Virginica</span>
                  </div>
                </div>
              </div>
              
              <div className="h-[400px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E6EAF1" />
                    <XAxis 
                      type="number" 
                      dataKey="x" 
                      name={featureX} 
                      unit="cm" 
                      domain={['auto', 'auto']}
                      label={{ value: FEATURES.find(f => f.id === featureX)?.label, position: 'bottom', offset: 0 }}
                    />
                    <YAxis 
                      type="number" 
                      dataKey="y" 
                      name={featureY} 
                      unit="cm" 
                      domain={['auto', 'auto']}
                      label={{ value: FEATURES.find(f => f.id === featureY)?.label, angle: -90, position: 'insideLeft' }}
                    />
                    <Tooltip 
                      cursor={{ strokeDasharray: '3 3' }} 
                      content={({ active, payload }) => {
                        if (active && payload && payload.length) {
                          const data = payload[0].payload;
                          return (
                            <div className="bg-white p-3 border border-[#E6EAF1] shadow-xl rounded-lg text-xs">
                              <p className="font-bold text-[#FF4B4B] mb-1 uppercase tracking-wider">{data.species}</p>
                              <p>{FEATURES.find(f => f.id === featureX)?.label}: {data.x}cm</p>
                              <p>{FEATURES.find(f => f.id === featureY)?.label}: {data.y}cm</p>
                            </div>
                          );
                        }
                        return null;
                      }}
                    />
                    {/* Background Grid Points (Decision Boundaries) */}
                    <Scatter name="Boundary" data={boundaryData} shape="rect">
                      {boundaryData.map((entry, index) => (
                        <Cell key={`cell-bg-${index}`} fill={entry.fill} />
                      ))}
                    </Scatter>
                    {/* Real Data Points */}
                    <Scatter name="Iris Data" data={chartData}>
                      {chartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.fill} stroke="white" strokeWidth={1} />
                      ))}
                    </Scatter>
                    {/* Custom Input Point */}
                    <Scatter name="Your Input" data={[{ x: customInput[featureX], y: customInput[featureY] }]}>
                      <Cell fill="#FF4B4B" stroke="white" strokeWidth={2} r={8} />
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="space-y-6">
              <div className="bg-[#FF4B4B] text-white rounded-2xl p-6 shadow-lg shadow-[#FF4B4B]/20">
                <div className="flex items-center gap-2 mb-4 opacity-80">
                  <Target className="w-5 h-5" />
                  <span className="text-sm font-semibold uppercase tracking-wider">Prediction</span>
                </div>
                <div className="text-4xl font-black mb-2 capitalize">
                  {predictionResult}
                </div>
                <p className="text-sm opacity-90 leading-relaxed">
                  Based on the {k} nearest neighbors in the feature space, your flower is classified as <strong>Iris {predictionResult}</strong>.
                </p>
              </div>

              <div className="bg-white rounded-2xl p-6 border border-[#E6EAF1] shadow-sm">
                <h4 className="font-bold mb-4 flex items-center gap-2">
                  <ChevronRight className="w-4 h-4 text-[#FF4B4B]" />
                  Model Info
                </h4>
                <ul className="space-y-4 text-sm text-[#555]">
                  <li className="flex justify-between border-b border-[#F0F2F6] pb-2">
                    <span>Algorithm</span>
                    <span className="font-mono font-bold text-[#FF4B4B]">k-NN</span>
                  </li>
                  <li className="flex justify-between border-b border-[#F0F2F6] pb-2">
                    <span>Dataset</span>
                    <span className="font-bold">Iris (150 samples)</span>
                  </li>
                  <li className="flex justify-between border-b border-[#F0F2F6] pb-2">
                    <span>Features</span>
                    <span className="font-bold">4 Dimensions</span>
                  </li>
                  <li className="flex justify-between">
                    <span>Metric</span>
                    <span className="font-bold">Euclidean</span>
                  </li>
                </ul>
              </div>
            </div>
          </div>

          <footer className="pt-8 border-t border-[#E6EAF1] text-center text-[#888] text-xs">
            <p>The Iris dataset is a classic in machine learning, introduced by Ronald Fisher in 1936.</p>
          </footer>
        </div>
      </main>
    </div>
  );
}

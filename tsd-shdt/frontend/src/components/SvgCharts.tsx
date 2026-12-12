import React from 'react';

export interface BarDatum {
  label: string;
  value: number;
  ciLow?: number;
  ciHigh?: number;
  highlight?: boolean;
}

export const MetricBarChart: React.FC<{
  title: string;
  yLabel: string;
  data: BarDatum[];
  color?: string;
  unit?: string;
}> = ({ title, yLabel, data, color = '#3b82f6', unit = '' }) => {
  const width = 620;
  const height = 270;
  const padL = 62;
  const padR = 20;
  const padT = 36;
  const padB = 48;
  const cw = width - padL - padR;
  const ch = height - padT - padB;

  const maxRaw = Math.max(
    1e-6,
    ...data.map((d) => (d.ciHigh !== undefined ? d.ciHigh : d.value))
  );
  const maxVal = maxRaw * 1.15;
  const slot = cw / Math.max(1, data.length);
  const bw = Math.min(48, slot * 0.62);

  return (
    <div style={{ width: '100%', overflowX: 'auto' }}>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <text x={width / 2} y={20} textAnchor="middle" fill="#e2e8f0" fontSize="13" fontWeight="600">
          {title}
        </text>
        <text
          x={16}
          y={padT + ch / 2}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="11"
          transform={`rotate(-90 16 ${padT + ch / 2})`}
        >
          {yLabel}
        </text>
        <line x1={padL} y1={padT} x2={padL} y2={padT + ch} stroke="#475569" strokeWidth="1" />
        <line x1={padL} y1={padT + ch} x2={padL + cw} y2={padT + ch} stroke="#475569" strokeWidth="1" />

        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = maxVal * frac;
          const y = padT + ch - frac * ch;
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={padL + cw} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="10">
                {val >= 10 ? val.toFixed(1) : val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {data.map((d, idx) => {
          const cx = padL + idx * slot + slot / 2;
          const bh = (d.value / maxVal) * ch;
          const bx = cx - bw / 2;
          const by = padT + ch - bh;
          const fill = d.highlight ? '#14b8a6' : color;
          return (
            <g key={d.label}>
              <rect x={bx} y={by} width={bw} height={Math.max(1, bh)} rx={4} fill={fill} />
              <text x={cx} y={by - 6} textAnchor="middle" fill="#f8fafc" fontSize="10" fontWeight="600">
                {d.value.toFixed(2)}
                {unit}
              </text>
              {d.ciLow !== undefined && d.ciHigh !== undefined && (
                <g>
                  <line
                    x1={cx}
                    y1={padT + ch - (d.ciLow / maxVal) * ch}
                    x2={cx}
                    y2={padT + ch - (d.ciHigh / maxVal) * ch}
                    stroke="#f8fafc"
                    strokeWidth="1.4"
                  />
                </g>
              )}
              <text x={cx} y={padT + ch + 18} textAnchor="middle" fill="#cbd5e1" fontSize="10">
                {d.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

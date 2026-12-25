import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { BarChart, HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, TitleComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import { CanvasRenderer, SVGRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";

echarts.use([BarChart, HeatmapChart, LineChart, ScatterChart, GridComponent, LegendComponent, TitleComponent,
  TooltipComponent, VisualMapComponent, CanvasRenderer, SVGRenderer]);

export function exportChart(option: EChartsOption, name: string) {
  const chart = echarts.init(null, undefined, { renderer: "svg", ssr: true, width: 900, height: 420 });
  try {
    chart.setOption(option);
    const url = URL.createObjectURL(new Blob([chart.renderToSVGString()], { type: "image/svg+xml" }));
    const download = document.createElement("a");
    download.href = url;
    download.download = name + ".svg";
    download.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } finally {
    chart.dispose();
  }
}

export default function Chart({ option, onTimeClick }: { option: EChartsOption; onTimeClick?: (t: number) => void }) {
  const host = useRef<HTMLDivElement>(null);
  const instance = useRef<echarts.ECharts | null>(null);
  const handler = useRef(onTimeClick);
  handler.current = onTimeClick;
  useEffect(() => {
    if (!host.current) return;
    const chart = echarts.init(host.current, undefined, { renderer: "canvas" });
    instance.current = chart;
    chart.on("click", e => {
      const point = e.value;
      if (Array.isArray(point) && typeof point[0] === "number") handler.current?.(point[0]);
    });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(host.current);
    return () => { observer.disconnect(); chart.dispose(); instance.current = null; };
  }, []);
  useEffect(() => { instance.current?.setOption(option, { replaceMerge: ["series"] }); }, [option]);
  return <div className="echart-canvas" ref={host} role="img" aria-label="Interactive time-series chart" />;
}

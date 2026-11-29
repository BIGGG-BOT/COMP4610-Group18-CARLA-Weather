param([Parameter(Mandatory=$true)][string]$ReportDirectory)
# Windows built-in chart library; no package installation or GPU required.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$root = (Resolve-Path -LiteralPath $ReportDirectory).Path
$data = Get-Content -LiteralPath (Join-Path $root 'geometry_audit.json') -Raw | ConvertFrom-Json
$font = [System.Drawing.Font]::new('Microsoft YaHei', 13)
$chart = [System.Windows.Forms.DataVisualization.Charting.Chart]::new()
$chart.Width = 1500; $chart.Height = 1140; $chart.BackColor = 'White'
[void]$chart.Titles.Add('几何接口一致性检查与原诊断证据时间')
$chart.Titles[0].Font = [System.Drawing.Font]::new('Microsoft YaHei', 21)
$ids = @('model_ClearNoon_10_geometry_bias','model_HardRainNoon_10_geometry_bias','model_HardRainNoon_20_geometry_bias')
$labels = @('晴天 10 km/h','强雨 10 km/h','强雨 20 km/h')
for ($panel = 0; $panel -lt 3; $panel++) {
    $index = -1
    for ($j = 0; $j -lt $data.runs.Count; $j++) { if ($data.runs[$j].case_id -eq $ids[$panel]) { $index = $j; break } }
    if ($index -lt 0) { throw 'Required case missing' }
    $run = $data.runs[$index]
    $area = [System.Windows.Forms.DataVisualization.Charting.ChartArea]::new("panel$panel")
    $area.Position = [System.Windows.Forms.DataVisualization.Charting.ElementPosition]::new(3, (8 + 28*$panel), 94, 27)
    $area.AxisX.Minimum = 0; $area.AxisX.Maximum = 13; $area.AxisX.Interval = 1
    $area.AxisX.Title = '仿真时间（秒）'; $area.AxisY.Title = '横向输出残差（米）'
    $area.AxisY.Minimum = 0; $area.AxisY.Maximum = 7; $area.AxisY.Interval = 1
    foreach ($axis in @($area.AxisX, $area.AxisY)) {
        $axis.LabelStyle.Font = $font; $axis.TitleFont = $font
        $axis.MajorGrid.LineColor = [System.Drawing.Color]::FromArgb(230,230,230)
    }
    $chart.ChartAreas.Add($area)
    $series = [System.Windows.Forms.DataVisualization.Charting.Series]::new($labels[$panel])
    $series.ChartArea = $area.Name; $series.ChartType = 'Point'; $series.MarkerSize = 4
    $series.Color = [System.Drawing.Color]::FromArgb(25,105,165)
    $trace = Import-Csv -LiteralPath (Join-Path $root ('trace_{0:D3}.csv' -f $index))
    foreach ($point in $trace) { [void]$series.Points.AddXY([double]$point.sim_s, [double]$point.lateral_residual_m) }
    $chart.Series.Add($series)
    $times = @([double]$run.episodes[0].start_s, [double]$run.v4_evidence_onsets_s.geometry_estimation, [double]$run.v4_evidence_onsets_s.perception)
    $names = @('接口不一致', '原几何证据', '原感知证据')
    $colors = @('SeaGreen','DarkOrange','Firebrick')
    for ($k=0; $k -lt 3; $k++) {
        $line = [System.Windows.Forms.DataVisualization.Charting.StripLine]::new()
        $line.IntervalOffset = $times[$k]; $line.BorderColor = $colors[$k]; $line.BorderWidth = 2
        $line.Text = ('{0} {1:F2}s' -f $names[$k], $times[$k]); $line.Font = [System.Drawing.Font]::new('Microsoft YaHei', 11)
        $line.TextLineAlignment = 'Far'; $line.TextAlignment = 'Near'
        $area.AxisX.StripLines.Add($line)
    }
    $title = [System.Windows.Forms.DataVisualization.Charting.Title]::new($labels[$panel])
    $title.Position = [System.Windows.Forms.DataVisualization.Charting.ElementPosition]::new(12, (6 + 28*$panel), 70, 4)
    $title.Alignment = 'MiddleLeft'; $title.Font = [System.Drawing.Font]::new('Microsoft YaHei', 15)
    $chart.Titles.Add($title)
}
$footer = $chart.Titles.Add('历史开发数据；散点为检测框输出。接口报警不等于风险起点，也不证明唯一碰撞根因。')
$footer.Docking = 'Bottom'; $footer.Font = $font
$chart.SaveImage((Join-Path $root 'geometry_timeline.png'), 'Png')
$chart.Dispose()
Write-Output 'Saved geometry_timeline.png'

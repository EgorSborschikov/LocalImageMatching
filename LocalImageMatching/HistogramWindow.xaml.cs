using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;

namespace LocalImageMatching
{
    /// <summary>
    /// Логика взаимодействия для HistogramWindow.xaml
    /// </summary>
    public partial class HistogramWindow : Window
    {
        private List<MatchingData> _matches;
        private bool _isInlierMode = true;

        public HistogramWindow(List<MatchingData> matches)
        {
            InitializeComponent();
            _matches = matches;

            // Настройка слайдера
            sliderThreshold.ValueChanged += SliderThreshold_ValueChanged;

            // Отрисовка гистограммы
            Loaded += (s, e) => DrawHistogram();
        }

        private void SliderThreshold_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
        {
            txtThreshold.Text = sliderThreshold.Value.ToString("F2");
            DrawHistogram();
        }

        private void CanvasHistogram_SizeChanged(object sender, SizeChangedEventArgs e)
        {
            DrawHistogram();
        }

        private void DrawHistogram()
        {
            canvasHistogram.Children.Clear();
            if (_matches == null || _matches.Count == 0) return;

            // Фильтрация по порогу уверенности
            float threshold = (float)sliderThreshold.Value;
            var filteredMatches = _matches.Where(m => m.Confidence >= threshold).ToList();

            if (filteredMatches.Count == 0)
            {
                ShowEmptyState();
                UpdateStatistics(filteredMatches);
                return;
            }

            var distances = filteredMatches.Select(m => (double)m.Distance).ToList();
            double maxDist = distances.Max();
            double minDist = distances.Min();
            double range = maxDist - minDist;

            if (range < 0.0001) range = 1;

            // Настройка параметров отрисовки
            double canvasWidth = canvasHistogram.ActualWidth > 0 ? canvasHistogram.ActualWidth : 700;
            double canvasHeight = canvasHistogram.ActualHeight > 0 ? canvasHistogram.ActualHeight : 400;

            double margin = 60;
            double plotWidth = canvasWidth - margin * 2 - 20;
            double plotHeight = canvasHeight - margin * 2 - 20;

            // Вычисление гистограммы
            int bins = Math.Min(30, filteredMatches.Count);
            var histogram = new int[bins];
            var confidenceMap = new float[bins];
            var inlierCounts = new int[bins]; // Для отображения inliers/outliers

            foreach (var match in filteredMatches)
            {
                int bin = (int)((match.Distance - minDist) / range * (bins - 1));
                bin = Math.Min(bin, bins - 1);
                histogram[bin]++;

                // Для inliers/outliers используем Distance как прокси для уверенности
                // В реальном приложении можно использовать дополнительную информацию
                if (match.Confidence > 0.6)
                    inlierCounts[bin]++;
            }

            int maxCount = histogram.Max();
            if (maxCount == 0) return;

            // Отрисовка осей
            var axisPen = new Pen(Brushes.Black, 1.5);
            canvasHistogram.Children.Add(new Line
            {
                X1 = margin,
                Y1 = margin,
                X2 = margin,
                Y2 = canvasHeight - margin,
                Stroke = Brushes.Black,
                StrokeThickness = 1.5
            });
            canvasHistogram.Children.Add(new Line
            {
                X1 = margin,
                Y1 = canvasHeight - margin,
                X2 = canvasWidth - margin,
                Y2 = canvasHeight - margin,
                Stroke = Brushes.Black,
                StrokeThickness = 1.5
            });

            // Отрисовка столбцов
            double barWidth = plotWidth / bins * 0.8;
            double gap = plotWidth / bins * 0.2;

            for (int i = 0; i < bins; i++)
            {
                double height = maxCount > 0 ? (double)histogram[i] / maxCount * plotHeight : 0;
                double x = margin + i * (barWidth + gap) + gap / 2;
                double y = canvasHeight - margin - height;

                // Столбец
                var rect = new Rectangle
                {
                    Width = barWidth,
                    Height = height,
                    Fill = i % 2 == 0 ? new SolidColorBrush(Color.FromRgb(66, 165, 245))
                                       : new SolidColorBrush(Color.FromRgb(100, 181, 246)),
                    Stroke = new SolidColorBrush(Color.FromRgb(13, 71, 161)),
                    StrokeThickness = 0.5,
                    RadiusX = 2,
                    RadiusY = 2
                };
                Canvas.SetLeft(rect, x);
                Canvas.SetTop(rect, y);
                canvasHistogram.Children.Add(rect);

                // Подписи оси X
                if (i % Math.Max(1, bins / 10) == 0 || i == bins - 1)
                {
                    var label = new TextBlock
                    {
                        Text = $"{minDist + (i + 0.5) * range / bins:F1}",
                        FontSize = 9,
                        Foreground = Brushes.Gray,
                        TextAlignment = TextAlignment.Center
                    };
                    Canvas.SetLeft(label, x + barWidth / 2 - 15);
                    Canvas.SetTop(label, canvasHeight - margin + 5);
                    canvasHistogram.Children.Add(label);
                }

                // Подписи с количеством сверху столбцов
                if (height > 15)
                {
                    var countLabel = new TextBlock
                    {
                        Text = histogram[i].ToString(),
                        FontSize = 8,
                        Foreground = Brushes.DarkGray,
                        TextAlignment = TextAlignment.Center
                    };
                    Canvas.SetLeft(countLabel, x + barWidth / 2 - 10);
                    Canvas.SetTop(countLabel, y - 15);
                    canvasHistogram.Children.Add(countLabel);
                }
            }

            // Добавление статистических линий
            double avgX = margin + ((distances.Average() - minDist) / range) * plotWidth;
            AddVerticalLine(canvasHistogram, avgX, margin, canvasHeight - margin,
                new SolidColorBrush(Color.FromRgb(255, 152, 0)), 2, "среднее");

            // Добавление медианы
            var sorted = distances.OrderBy(d => d).ToList();
            double median = sorted[sorted.Count / 2];
            double medianX = margin + ((median - minDist) / range) * plotWidth;
            AddVerticalLine(canvasHistogram, medianX, margin, canvasHeight - margin,
                new SolidColorBrush(Color.FromRgb(76, 175, 80)), 1.5, "медиана");

            // Заголовки осей
            AddAxisLabel(canvasHistogram, "Расстояние", canvasWidth / 2, canvasHeight - 5, 10, Brushes.Gray);
            AddAxisLabel(canvasHistogram, "Количество совпадений", 20, canvasHeight / 2, 10, Brushes.Gray, true);

            // Легенда
            AddLegend(canvasHistogram, canvasWidth - 180, margin + 10);

            // Обновление статистики
            UpdateStatistics(filteredMatches);
        }

        private void AddVerticalLine(Canvas canvas, double x, double y1, double y2, Brush color, double thickness, string label)
        {
            if (x < 0 || x > canvas.ActualWidth) return;

            canvas.Children.Add(new Line
            {
                X1 = x,
                Y1 = y1,
                X2 = x,
                Y2 = y2,
                Stroke = color,
                StrokeThickness = thickness,
                StrokeDashArray = new DoubleCollection { 4, 4 }
            });

            // Подпись
            var labelText = new TextBlock
            {
                Text = label,
                FontSize = 8,
                Foreground = color,
                Background = new SolidColorBrush(Color.FromArgb(200, 255, 255, 255)),
                Padding = new Thickness(2)
            };
            Canvas.SetLeft(labelText, x - 15);
            Canvas.SetTop(labelText, y1 - 20);
            canvas.Children.Add(labelText);
        }

        private void AddAxisLabel(Canvas canvas, string text, double x, double y, double fontSize, Brush color, bool rotated = false)
        {
            var label = new TextBlock
            {
                Text = text,
                FontSize = fontSize,
                Foreground = color,
                FontWeight = FontWeights.Medium
            };

            if (rotated)
            {
                label.RenderTransform = new RotateTransform(-90);
                Canvas.SetLeft(label, x - 20);
                Canvas.SetTop(label, y);
            }
            else
            {
                Canvas.SetLeft(label, x - 30);
                Canvas.SetTop(label, y);
            }
            canvas.Children.Add(label);
        }

        private void AddLegend(Canvas canvas, double x, double y)
        {
            var legendItems = new[]
            {
                new { Color = "#42A5F5", Text = "Совпадения" },
                new { Color = "#FF9800", Text = "Среднее" },
                new { Color = "#4CAF50", Text = "Медиана" }
            };

            double currentY = y;
            foreach (var item in legendItems)
            {
                var rect = new Rectangle
                {
                    Width = 12,
                    Height = 12,
                    Fill = new SolidColorBrush((Color)ColorConverter.ConvertFromString(item.Color)),
                    Margin = new Thickness(0, 0, 5, 0)
                };
                Canvas.SetLeft(rect, x);
                Canvas.SetTop(rect, currentY);
                canvas.Children.Add(rect);

                var label = new TextBlock
                {
                    Text = item.Text,
                    FontSize = 9,
                    Foreground = Brushes.Black
                };
                Canvas.SetLeft(label, x + 18);
                Canvas.SetTop(label, currentY - 2);
                canvas.Children.Add(label);

                currentY += 22;
            }
        }

        private void ShowEmptyState()
        {
            var text = new TextBlock
            {
                Text = "Нет совпадений с уверенностью выше порога",
                FontSize = 16,
                Foreground = Brushes.Gray,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center
            };
            Canvas.SetLeft(text, canvasHistogram.ActualWidth / 2 - 150);
            Canvas.SetTop(text, canvasHistogram.ActualHeight / 2 - 20);
            canvasHistogram.Children.Add(text);
        }

        private void UpdateStatistics(List<MatchingData> matches)
        {
            if (matches.Count == 0)
            {
                txtTotalMatches.Text = "0";
                txtAvgDistance.Text = "0.00";
                txtStdDev.Text = "0.00";
                return;
            }

            var distances = matches.Select(m => (double)m.Distance).ToList();
            double avg = distances.Average();
            double stdDev = Math.Sqrt(distances.Select(d => Math.Pow(d - avg, 2)).Average());

            txtTotalMatches.Text = matches.Count.ToString();
            txtAvgDistance.Text = avg.ToString("F3");
            txtStdDev.Text = stdDev.ToString("F3");

            // Изменение цвета в зависимости от значений
            txtAvgDistance.Foreground = avg < 1 ? new SolidColorBrush(Colors.Green) :
                                        avg < 2 ? new SolidColorBrush(Colors.Orange) :
                                        new SolidColorBrush(Colors.Red);
        }

        private void CloseButton_Click(object sender, RoutedEventArgs e)
        {
            Close();
        }

        private void CopyData_Click(object sender, RoutedEventArgs e)
        {
            if (_matches == null || _matches.Count == 0)
            {
                MessageBox.Show("Нет данных для копирования!", "Информация",
                    MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }

            var sb = new StringBuilder();
            sb.AppendLine("📊 ДАННЫЕ ГИСТОГРАММЫ");
            sb.AppendLine($"Всего совпадений: {_matches.Count}");
            sb.AppendLine($"Среднее расстояние: {_matches.Average(m => m.Distance):F3}");
            sb.AppendLine($"Стандартное отклонение: {Math.Sqrt(_matches.Select(m => Math.Pow(m.Distance - _matches.Average(mm => mm.Distance), 2)).Average()):F3}");
            sb.AppendLine($"Мин: {_matches.Min(m => m.Distance):F3}, Макс: {_matches.Max(m => m.Distance):F3}");
            sb.AppendLine();
            sb.AppendLine("ДЕТАЛЬНЫЕ ДАННЫЕ (индекс, расстояние, уверенность):");

            var sorted = _matches.OrderBy(m => m.Distance).ToList();
            for (int i = 0; i < Math.Min(100, sorted.Count); i++)
            {
                sb.AppendLine($"{i + 1,-5} {sorted[i].Distance:F3}  {sorted[i].Confidence:F3}");
            }
            if (sorted.Count > 100)
                sb.AppendLine($"... и еще {sorted.Count - 100} записей");

            Clipboard.SetText(sb.ToString());
            MessageBox.Show("Данные скопированы в буфер обмена!", "Готово",
                MessageBoxButton.OK, MessageBoxImage.Information);
        }

        private void Refresh_Click(object sender, RoutedEventArgs e)
        {
            DrawHistogram();
        }
    }
}

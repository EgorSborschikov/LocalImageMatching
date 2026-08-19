using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Win32;
using OpenCvSharp;
using OpenCvSharp.Features2D;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace LocalImageMatching
{
    public partial class MainWindow : System.Windows.Window
    {
        private Mat _templateImage;
        private Mat _testImage;
        private Mat _resultImage;

        private List<MatchingData> _matchData = new();

        private double _processingTime;
        private int _totalMatches;
        private int _inliersCount;

        public MainWindow()
        {
            InitializeComponent();

            Loaded += async (_, _) =>
            {
                await EnsureModelsLoaded();
            };

            CheckModelsDirectory();
        }

        #region Models

        private async Task EnsureModelsLoaded()
        {
            try
            {
                txtStatus.Text = "Проверка моделей...";
                txtStatus.Foreground = new SolidColorBrush(Colors.Orange);

                if (!ModelHelper.ValidateModels())
                {
                    txtStatus.Text = "Загрузка моделей...";
                    txtStatus.Foreground =
                        new SolidColorBrush(Colors.Orange);

                    bool success =
                        await ModelHelper.DownloadModelsAsync();

                    if (!success)
                    {
                        txtStatus.Text =
                            "Модели не загружены. SIFT и ORB доступны.";
                        txtStatus.Foreground =
                            new SolidColorBrush(Colors.Orange);

                        return;
                    }
                }

                txtStatus.Text =
                    "Модели найдены. SIFT и ORB готовы.";
                txtStatus.Foreground =
                    new SolidColorBrush(Colors.Green);
            }
            catch (Exception ex)
            {
                Debug.WriteLine(
                    $"Ошибка проверки моделей: {ex.Message}");

                txtStatus.Text =
                    "SIFT и ORB готовы. ONNX недоступен.";
                txtStatus.Foreground =
                    new SolidColorBrush(Colors.Orange);
            }
        }

        private void CheckModelsDirectory()
        {
            string modelsDir =
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "models");

            if (!Directory.Exists(modelsDir))
            {
                Directory.CreateDirectory(modelsDir);
            }

            var files =
                Directory.GetFiles(
                    modelsDir,
                    "*.onnx");

            Debug.WriteLine(
                $"Моделей ONNX: {files.Length}");

            foreach (var file in files)
            {
                Debug.WriteLine(
                    $"  {Path.GetFileName(file)}");
            }
        }

        #endregion

        #region Image loading

        private void BtnLoadTemplate_Click(
            object sender,
            RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter =
                    "Image files (*.jpg;*.jpeg;*.png;*.bmp)|*.jpg;*.jpeg;*.png;*.bmp",
                Title =
                    "Выберите эталонное изображение"
            };

            if (dialog.ShowDialog() != true)
                return;

            _templateImage?.Dispose();

            _templateImage =
                Cv2.ImRead(
                    dialog.FileName,
                    ImreadModes.Color);

            if (_templateImage == null ||
                _templateImage.Empty())
            {
                MessageBox.Show(
                    "Не удалось загрузить эталонное изображение.",
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);

                return;
            }

            imgTemplate.Source =
                MatToBitmapSource(_templateImage);

            txtStatus.Text =
                "Эталон загружен";

            txtStatus.Foreground =
                new SolidColorBrush(Colors.Green);
        }

        private void BtnLoadTest_Click(
            object sender,
            RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter =
                    "Image files (*.jpg;*.jpeg;*.png;*.bmp)|*.jpg;*.jpeg;*.png;*.bmp",
                Title =
                    "Выберите контрольное изображение"
            };

            if (dialog.ShowDialog() != true)
                return;

            _testImage?.Dispose();

            _testImage =
                Cv2.ImRead(
                    dialog.FileName,
                    ImreadModes.Color);

            if (_testImage == null ||
                _testImage.Empty())
            {
                MessageBox.Show(
                    "Не удалось загрузить контрольное изображение.",
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);

                return;
            }

            imgTest.Source =
                MatToBitmapSource(_testImage);

            txtStatus.Text =
                "Контрольное загружено";

            txtStatus.Foreground =
                new SolidColorBrush(Colors.Green);
        }

        #endregion

        #region Comparison

        private async void BtnCompare_Click(
            object sender,
            RoutedEventArgs e)
        {
            if (_templateImage == null ||
                _testImage == null ||
                _templateImage.Empty() ||
                _testImage.Empty())
            {
                MessageBox.Show(
                    "Сначала загрузите оба изображения!",
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Warning);

                return;
            }

            btnCompare.IsEnabled = false;

            txtStatus.Text =
                "Обработка...";

            txtStatus.Foreground =
                new SolidColorBrush(Colors.Orange);

            try
            {
                string method =
                    (cmbMethod.SelectedItem as ComboBoxItem)
                    ?.Content?
                    .ToString() ?? "SIFT";

                IMatchingAlgorithm algorithm;

                if (method.Contains(
                        "ORB",
                        StringComparison.OrdinalIgnoreCase))
                {
                    algorithm =
                        new OrbAlgorithm();
                }
                else if (method.Contains(
                             "SuperGlue",
                             StringComparison.OrdinalIgnoreCase))
                {
                    algorithm =
                        new SuperGlueAlgorithm();
                }
                else
                {
                    algorithm =
                        new SiftAlgorithm();
                }

                var stopwatch =
                    Stopwatch.StartNew();

                MatchResult result =
                    await Task.Run(
                        () =>
                            algorithm.Match(
                                _templateImage,
                                _testImage));

                stopwatch.Stop();

                _processingTime =
                    stopwatch.Elapsed.TotalMilliseconds;

                _matchData =
                    result?.Matches ??
                    new List<MatchingData>();

                _totalMatches =
                    _matchData.Count;

                _inliersCount =
                    result?.Inliers ?? 0;

                _resultImage =
                    result?.ResultImage;

                if (_resultImage != null &&
                    !_resultImage.Empty())
                {
                    imgResult.Source =
                        MatToBitmapSource(
                            _resultImage);
                }

                UpdateMetrics();

                CalculateAdditionalMetrics(
                    _matchData);

                DrawDistanceDistribution(
                    _matchData);

                UpdateProgressBar();

                txtStatus.Text =
                    "Готово";

                txtStatus.Foreground =
                    new SolidColorBrush(
                        Colors.Green);
            }
            catch (Exception ex)
            {
                txtStatus.Text =
                    $"Ошибка: {ex.Message}";

                txtStatus.Foreground =
                    new SolidColorBrush(
                        Colors.Red);

                MessageBox.Show(
                    ex.ToString(),
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);
            }
            finally
            {
                btnCompare.IsEnabled = true;
            }
        }

        #endregion

        #region Metrics

        private void UpdateMetrics()
        {
            txtMatches.Text =
                $"Совпадений: {_totalMatches}";

            txtTime.Text =
                $"Время: {_processingTime:F0} мс";

            double ratio =
                _totalMatches > 0
                    ? (double)_inliersCount /
                      _totalMatches *
                      100.0
                    : 0.0;

            txtInliers.Text =
                $"Inliers: {_inliersCount} ({ratio:F1}%)";

            // Это именно доля inliers.
            // Искусственное умножение на 1.5 убрано.
            txtAccuracy.Text =
                $"Точность: {ratio:F1}%";
        }

        private void CalculateAdditionalMetrics(
            List<MatchingData> matches)
        {
            if (matches == null ||
                matches.Count == 0)
            {
                lblKeypoints1.Text =
                    "Ключевые точки (эталон): 0";

                lblKeypoints2.Text =
                    "Ключевые точки (контрольное): 0";

                lblMatchesRatio.Text =
                    "Соотношение совпадений: 0%";

                lblAvgDistance.Text =
                    "Среднее расстояние: 0";

                lblStdDev.Text =
                    "Стандартное отклонение: 0";

                lblHomography.Text =
                    "Гомография: не вычислена";

                return;
            }

            var distances =
                matches
                    .Select(m => (double)m.Distance)
                    .ToList();

            double avg =
                distances.Average();

            double variance =
                distances
                    .Select(
                        d =>
                            Math.Pow(
                                d - avg,
                                2))
                    .Average();

            double stdDev =
                Math.Sqrt(variance);

            int unique1 =
                matches
                    .Select(
                        m => m.Keypoint1Index)
                    .Distinct()
                    .Count();

            int unique2 =
                matches
                    .Select(
                        m => m.Keypoint2Index)
                    .Distinct()
                    .Count();

            double matchRatio =
                unique1 > 0
                    ? (double)_totalMatches /
                      unique1 *
                      100.0
                    : 0.0;

            lblKeypoints1.Text =
                $"Ключевые точки (эталон): {unique1}";

            lblKeypoints2.Text =
                $"Ключевые точки (контрольное): {unique2}";

            lblMatchesRatio.Text =
                $"Соотношение совпадений: {matchRatio:F1}%";

            lblAvgDistance.Text =
                $"Среднее расстояние: {avg:F2}";

            lblStdDev.Text =
                $"Стандартное отклонение: {stdDev:F2}";

            lblHomography.Text =
                _inliersCount >= 4
                    ? "Гомография: вычислена ✓"
                    : "Гомография: недостаточно inliers";
        }

        private void UpdateProgressBar()
        {
            double quality =
                _totalMatches > 0
                    ? (double)_inliersCount /
                      _totalMatches *
                      100.0
                    : 0.0;

            quality =
                Math.Clamp(
                    quality,
                    0.0,
                    100.0);

            progressMatch.Value =
                quality;

            if (quality >= 70)
            {
                progressMatch.Foreground =
                    new SolidColorBrush(
                        Colors.Green);
            }
            else if (quality >= 40)
            {
                progressMatch.Foreground =
                    new SolidColorBrush(
                        Colors.Orange);
            }
            else
            {
                progressMatch.Foreground =
                    new SolidColorBrush(
                        Colors.Red);
            }
        }

        #endregion

        #region Distance graph

        private void DrawDistanceDistribution(
            List<MatchingData> matches)
        {
            canvasDistances.Children.Clear();

            if (matches == null ||
                matches.Count == 0)
            {
                return;
            }

            var distances =
                matches
                    .Select(m => (double)m.Distance)
                    .ToList();

            double min =
                distances.Min();

            double max =
                distances.Max();

            double range =
                max - min;

            if (range < 0.000001)
                range = 1.0;

            int bins =
                Math.Min(
                    20,
                    Math.Max(
                        1,
                        matches.Count));

            int[] histogram =
                new int[bins];

            foreach (double d in distances)
            {
                int bin =
                    (int)(
                        (d - min) /
                        range *
                        (bins - 1));

                bin =
                    Math.Clamp(
                        bin,
                        0,
                        bins - 1);

                histogram[bin]++;
            }

            int maxCount =
                histogram.Max();

            double width =
                canvasDistances.ActualWidth > 0
                    ? canvasDistances.ActualWidth
                    : 500;

            double height =
                canvasDistances.ActualHeight > 0
                    ? canvasDistances.ActualHeight
                    : 200;

            double barWidth =
                width / bins;

            double maxBarHeight =
                Math.Max(
                    1,
                    height - 30);

            for (int i = 0;
                 i < bins;
                 i++)
            {
                double barHeight =
                    maxCount > 0
                        ? (double)histogram[i] /
                          maxCount *
                          maxBarHeight
                        : 0;

                double x =
                    i * barWidth;

                double y =
                    height -
                    barHeight -
                    10;

                var rectangle =
                    new System.Windows.Shapes.Rectangle
                    {
                        Width =
                            barWidth * 0.8,

                        Height =
                            barHeight,

                        Fill =
                            new SolidColorBrush(
                                Colors.SteelBlue),

                        Stroke =
                            new SolidColorBrush(
                                Colors.DarkBlue),

                        StrokeThickness = 0.5
                    };

                Canvas.SetLeft(
                    rectangle,
                    x + barWidth * 0.1);

                Canvas.SetTop(
                    rectangle,
                    y);

                canvasDistances.Children.Add(
                    rectangle);
            }
        }

        #endregion

        #region Bitmap

        private BitmapSource MatToBitmapSource(
            Mat mat)
        {
            if (mat == null ||
                mat.Empty())
            {
                return null;
            }

            Mat converted =
                new Mat();

            try
            {
                if (mat.Channels() == 1)
                {
                    Cv2.CvtColor(
                        mat,
                        converted,
                        ColorConversionCodes.GRAY2BGR);
                }
                else if (mat.Channels() == 3)
                {
                    if (mat.Depth() != MatType.CV_8U)
                    {
                        mat.ConvertTo(
                            converted,
                            MatType.CV_8UC3);
                    }
                    else
                    {
                        converted =
                            mat.Clone();
                    }
                }
                else if (mat.Channels() == 4)
                {
                    Cv2.CvtColor(
                        mat,
                        converted,
                        ColorConversionCodes.BGRA2BGR);
                }
                else
                {
                    return null;
                }

                if (converted.Type() !=
                    MatType.CV_8UC3)
                {
                    Mat temp =
                        new Mat();

                    converted.ConvertTo(
                        temp,
                        MatType.CV_8UC3);

                    converted.Dispose();
                    converted = temp;
                }

                var bitmap =
                    new WriteableBitmap(
                        converted.Cols,
                        converted.Rows,
                        96,
                        96,
                        PixelFormats.Bgr24,
                        null);

                bitmap.WritePixels(
                    new Int32Rect(
                        0,
                        0,
                        converted.Cols,
                        converted.Rows),
                    converted.Data,
                    checked(
                        (int)(
                            converted.Total() *
                            converted.ElemSize())),
                    checked(
                        (int)converted.Step()));

                return bitmap;
            }
            finally
            {
                converted.Dispose();
            }
        }

        #endregion

        #region Histogram

        private void BtnShowHistogram_Click(
            object sender,
            RoutedEventArgs e)
        {
            if (_matchData == null ||
                _matchData.Count == 0)
            {
                MessageBox.Show(
                    "Сначала выполните сравнение!",
                    "Информация",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information);

                return;
            }

            var window =
                new HistogramWindow(
                    _matchData);

            window.ShowDialog();
        }

        #endregion

        #region Copy metrics

        private void BtnCopyMetrics_Click(
            object sender,
            RoutedEventArgs e)
        {
            if (_matchData == null ||
                _matchData.Count == 0)
            {
                MessageBox.Show(
                    "Нет данных для копирования!",
                    "Информация",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information);

                return;
            }

            var sb =
                new StringBuilder();

            sb.AppendLine(
                "ОТЧЕТ О СОПОСТАВЛЕНИИ ИЗОБРАЖЕНИЙ");

            sb.AppendLine(
                $"Метод: {(cmbMethod.SelectedItem as ComboBoxItem)?.Content}");

            sb.AppendLine(
                $"Время обработки: {_processingTime:F0} мс");

            sb.AppendLine(
                $"Всего совпадений: {_totalMatches}");

            sb.AppendLine(
                $"Inliers: {_inliersCount}");

            sb.AppendLine(
                $"Точность: {txtAccuracy.Text}");

            sb.AppendLine(
                $"Среднее расстояние: {lblAvgDistance.Text}");

            sb.AppendLine(
                $"Стандартное отклонение: {lblStdDev.Text}");

            sb.AppendLine(
                $"Гомография: {lblHomography.Text}");

            Clipboard.SetText(
                sb.ToString());

            MessageBox.Show(
                "Метрики скопированы.",
                "Готово",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
        }

        #endregion

        #region Reset

        private void BtnReset_Click(
            object sender,
            RoutedEventArgs e)
        {
            _templateImage?.Dispose();
            _testImage?.Dispose();
            _resultImage?.Dispose();

            _templateImage = null;
            _testImage = null;
            _resultImage = null;

            _matchData.Clear();

            _processingTime = 0;
            _totalMatches = 0;
            _inliersCount = 0;

            imgTemplate.Source = null;
            imgTest.Source = null;
            imgResult.Source = null;

            canvasDistances.Children.Clear();

            txtMatches.Text =
                "Совпадений: 0";

            txtTime.Text =
                "Время: 0 мс";

            txtAccuracy.Text =
                "Точность: 0%";

            txtInliers.Text =
                "Inliers: 0";

            txtStatus.Text =
                "Готов";

            txtStatus.Foreground =
                new SolidColorBrush(
                    Colors.Blue);

            lblKeypoints1.Text =
                "Ключевые точки (эталон): 0";

            lblKeypoints2.Text =
                "Ключевые точки (контрольное): 0";

            lblMatchesRatio.Text =
                "Соотношение совпадений: 0%";

            lblAvgDistance.Text =
                "Среднее расстояние: 0";

            lblStdDev.Text =
                "Стандартное отклонение: 0";

            lblHomography.Text =
                "Гомография: не вычислена";

            progressMatch.Value = 0;
        }

        #endregion

        #region Export

        private void BtnExport_Click(
            object sender,
            RoutedEventArgs e)
        {
            if (_matchData == null ||
                _matchData.Count == 0)
            {
                MessageBox.Show(
                    "Нет данных для экспорта!",
                    "Информация",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information);

                return;
            }

            var dialog =
                new SaveFileDialog
                {
                    Filter =
                        "Text file (*.txt)|*.txt|CSV file (*.csv)|*.csv",

                    FileName =
                        $"matching_report_{DateTime.Now:yyyyMMdd_HHmmss}"
                };

            if (dialog.ShowDialog() != true)
                return;

            try
            {
                var sb =
                    new StringBuilder();

                if (dialog.FileName.EndsWith(
                        ".csv",
                        StringComparison.OrdinalIgnoreCase))
                {
                    sb.AppendLine(
                        "Index,Distance,Keypoint1,Keypoint2,Confidence");

                    for (int i = 0;
                         i < _matchData.Count;
                         i++)
                    {
                        var m =
                            _matchData[i];

                        sb.AppendLine(
                            $"{i}," +
                            $"{m.Distance:F4}," +
                            $"{m.Keypoint1Index}," +
                            $"{m.Keypoint2Index}," +
                            $"{m.Confidence:F4}");
                    }
                }
                else
                {
                    sb.AppendLine(
                        "ОТЧЕТ О СОПОСТАВЛЕНИИ ИЗОБРАЖЕНИЙ");

                    sb.AppendLine(
                        $"Дата: {DateTime.Now}");

                    sb.AppendLine(
                        $"Метод: {(cmbMethod.SelectedItem as ComboBoxItem)?.Content}");

                    sb.AppendLine(
                        $"Время: {_processingTime:F0} мс");

                    sb.AppendLine(
                        $"Совпадений: {_totalMatches}");

                    sb.AppendLine(
                        $"Inliers: {_inliersCount}");

                    sb.AppendLine();

                    sb.AppendLine(
                        "Index\tDistance\tKeypoint1\tKeypoint2\tConfidence");

                    int count =
                        Math.Min(
                            1000,
                            _matchData.Count);

                    for (int i = 0;
                         i < count;
                         i++)
                    {
                        var m =
                            _matchData[i];

                        sb.AppendLine(
                            $"{i}\t" +
                            $"{m.Distance:F4}\t" +
                            $"{m.Keypoint1Index}\t" +
                            $"{m.Keypoint2Index}\t" +
                            $"{m.Confidence:F4}");
                    }
                }

                File.WriteAllText(
                    dialog.FileName,
                    sb.ToString());

                MessageBox.Show(
                    "Отчет сохранен.",
                    "Готово",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    ex.Message,
                    "Ошибка",
                    MessageBoxButton.OK,
                    MessageBoxImage.Error);
            }
        }

        #endregion

        #region Utility

        internal static Mat ToGray(
            Mat source)
        {
            var gray =
                new Mat();

            if (source.Channels() == 1)
            {
                source.CopyTo(gray);
            }
            else if (source.Channels() == 3)
            {
                Cv2.CvtColor(
                    source,
                    gray,
                    ColorConversionCodes.BGR2GRAY);
            }
            else if (source.Channels() == 4)
            {
                Cv2.CvtColor(
                    source,
                    gray,
                    ColorConversionCodes.BGRA2GRAY);
            }
            else
            {
                throw new ArgumentException(
                    "Неподдерживаемое количество каналов.");
            }

            return gray;
        }

        internal static MatchResult EmptyResult(
            Mat img1,
            Mat img2,
            string text)
        {
            Mat result =
                CreateSideBySide(
                    img1,
                    img2);

            Cv2.PutText(
                result,
                text,
                new OpenCvSharp.Point(
                    10,
                    30),
                HersheyFonts.HersheySimplex,
                0.7,
                Scalar.Red,
                2);

            return new MatchResult
            {
                ResultImage = result,
                Matches = new List<MatchingData>(),
                Inliers = 0
            };
        }

        internal static Mat CreateSideBySide(
            Mat img1,
            Mat img2)
        {
            if (img1 == null ||
                img1.Empty())
            {
                return img2?.Clone();
            }

            if (img2 == null ||
                img2.Empty())
            {
                return img1.Clone();
            }

            Mat left =
                img1;

            Mat right =
                img2;

            if (img1.Type() != img2.Type())
            {
                right =
                    new Mat();

                if (img2.Channels() ==
                    img1.Channels())
                {
                    img2.ConvertTo(
                        right,
                        img1.Type());
                }
                else
                {
                    right =
                        img2.Clone();
                }
            }

            Mat result =
                new Mat();

            Cv2.HConcat(
                left,
                right,
                result);

            if (!ReferenceEquals(
                    right,
                    img2))
            {
                right.Dispose();
            }

            return result;
        }

        #endregion
    }

    #region Data

    public interface IMatchingAlgorithm
    {
        MatchResult Match(
            Mat img1,
            Mat img2);
    }

    public class MatchResult
    {
        public Mat ResultImage { get; set; }

        public List<MatchingData> Matches { get; set; }
            = new();

        public int Inliers { get; set; }
    }

    public class MatchingData
    {
        public int Keypoint1Index { get; set; }

        public int Keypoint2Index { get; set; }

        public float Distance { get; set; }

        public float Confidence { get; set; } = 1.0f;
    }

    #endregion

    #region SIFT

    public class SiftAlgorithm : IMatchingAlgorithm
    {
        public MatchResult Match(Mat img1, Mat img2)
        {
            using var gray1 = new Mat();
            using var gray2 = new Mat();

            ConvertToGray(img1, gray1);
            ConvertToGray(img2, gray2);

            using var sift = SIFT.Create(5000);

            KeyPoint[] kp1 = Array.Empty<KeyPoint>();
            KeyPoint[] kp2 = Array.Empty<KeyPoint>();

            using var desc1 = new Mat();
            using var desc2 = new Mat();

            // ВАЖНО:
            // Detect не использует out в OpenCvSharp 4.13.
            kp1 = sift.Detect(gray1);
            kp2 = sift.Detect(gray2);

            if (kp1.Length == 0 || kp2.Length == 0)
            {
                return EmptyResult(img1, img2);
            }

            // Compute изменяет массив keypoints через ref.
            sift.Compute(gray1, ref kp1, desc1);
            sift.Compute(gray2, ref kp2, desc2);

            if (desc1.Empty() || desc2.Empty())
            {
                return EmptyResult(img1, img2);
            }

            using var flann = new FlannBasedMatcher();

            DMatch[] matches = flann.Match(desc1, desc2);

            if (matches == null || matches.Length == 0)
            {
                return EmptyResult(img1, img2);
            }

            var sorted = matches
                .OrderBy(m => m.Distance)
                .ToList();

            var goodMatches = new List<DMatch>();

            // Ratio test.
            // Для одного изображения Match() дает по одному
            // ближайшему совпадению, поэтому используем
            // относительный порог относительно распределения.
            float medianDistance = sorted
                .Select(m => m.Distance)
                .OrderBy(d => d)
                .ElementAt(sorted.Count / 2);

            float threshold = medianDistance * 1.5f;

            foreach (var match in sorted)
            {
                if (match.Distance <= threshold)
                {
                    goodMatches.Add(match);
                }

                if (goodMatches.Count >= 300)
                {
                    break;
                }
            }

            if (goodMatches.Count < 4)
            {
                goodMatches = sorted
                    .Take(Math.Min(50, sorted.Count))
                    .ToList();
            }

            var inliers = FilterByHomography(
                kp1,
                kp2,
                goodMatches);

            var resultImg = new Mat();

            Cv2.DrawMatches(
                img1,
                kp1,
                img2,
                kp2,
                inliers.ToArray(),
                resultImg,
                Scalar.Green,
                Scalar.Red,
                null,
                DrawMatchesFlags.Default);

            var matchData = inliers
                .Select(m => new MatchingData
                {
                    Keypoint1Index = m.QueryIdx,
                    Keypoint2Index = m.TrainIdx,
                    Distance = m.Distance,
                    Confidence = CalculateConfidence(
                        m.Distance,
                        medianDistance)
                })
                .ToList();

            return new MatchResult
            {
                ResultImage = resultImg,
                Matches = matchData,
                Inliers = inliers.Count
            };
        }

        private static void ConvertToGray(
            Mat source,
            Mat destination)
        {
            if (source == null || source.Empty())
            {
                throw new ArgumentException(
                    "Исходное изображение пустое.");
            }

            if (source.Channels() == 1)
            {
                source.CopyTo(destination);
            }
            else if (source.Channels() == 3)
            {
                Cv2.CvtColor(
                    source,
                    destination,
                    ColorConversionCodes.BGR2GRAY);
            }
            else if (source.Channels() == 4)
            {
                Cv2.CvtColor(
                    source,
                    destination,
                    ColorConversionCodes.BGRA2GRAY);
            }
            else
            {
                throw new InvalidOperationException(
                    "Неподдерживаемое количество каналов.");
            }
        }

        private static float CalculateConfidence(
            float distance,
            float medianDistance)
        {
            if (medianDistance <= 0.0001f)
                return 1.0f;

            float confidence =
                1.0f -
                distance /
                (medianDistance * 2.0f);

            return Math.Clamp(
                confidence,
                0.0f,
                1.0f);
        }

        private static MatchResult EmptyResult(
            Mat img1,
            Mat img2)
        {
            var resultImg = new Mat();

            if (img1 != null &&
                !img1.Empty() &&
                img2 != null &&
                !img2.Empty())
            {
                Cv2.HConcat(
                    img1,
                    img2,
                    resultImg);
            }
            else if (img1 != null &&
                     !img1.Empty())
            {
                resultImg = img1.Clone();
            }

            return new MatchResult
            {
                ResultImage = resultImg,
                Matches = new List<MatchingData>(),
                Inliers = 0
            };
        }

        private static List<DMatch> FilterByHomography(
            KeyPoint[] kp1,
            KeyPoint[] kp2,
            List<DMatch> matches)
        {
            if (matches == null ||
                matches.Count < 4)
            {
                return matches ??
                       new List<DMatch>();
            }

            var srcPts = matches
                .Select(m => kp1[m.QueryIdx].Pt)
                .ToArray();

            var dstPts = matches
                .Select(m => kp2[m.TrainIdx].Pt)
                .ToArray();

            using var srcMat =
                Mat.FromArray(srcPts);

            using var dstMat =
                Mat.FromArray(dstPts);

            using var mask =
                new Mat();

            try
            {
                using var homography =
                    Cv2.FindHomography(
                        srcMat,
                        dstMat,
                        HomographyMethods.Ransac,
                        3.0,
                        mask,
                        2000,
                        0.99);

                if (homography == null ||
                    homography.Empty() ||
                    mask.Empty())
                {
                    return new List<DMatch>();
                }

                var result =
                    new List<DMatch>();

                for (int i = 0;
                     i < matches.Count;
                     i++)
                {
                    if (mask.At<byte>(i, 0) != 0)
                    {
                        result.Add(matches[i]);
                    }
                }

                return result;
            }
            catch
            {
                return matches;
            }
        }
    }

    #endregion

    #region ORB

    public class OrbAlgorithm : IMatchingAlgorithm
    {
        public MatchResult Match(Mat img1, Mat img2)
        {
            using var gray1 = new Mat();
            using var gray2 = new Mat();

            ConvertToGray(img1, gray1);
            ConvertToGray(img2, gray2);

            using var orb = ORB.Create(5000);

            KeyPoint[] kp1 =
                orb.Detect(gray1);

            KeyPoint[] kp2 =
                orb.Detect(gray2);

            if (kp1.Length == 0 ||
                kp2.Length == 0)
            {
                return EmptyResult(img1, img2);
            }

            using var desc1 = new Mat();
            using var desc2 = new Mat();

            orb.Compute(
                gray1,
                ref kp1,
                desc1);

            orb.Compute(
                gray2,
                ref kp2,
                desc2);

            if (desc1.Empty() ||
                desc2.Empty())
            {
                return EmptyResult(img1, img2);
            }

            using var matcher =
                new BFMatcher(
                    NormTypes.Hamming,
                    false);

            DMatch[] matches =
                matcher.Match(
                    desc1,
                    desc2);

            if (matches == null ||
                matches.Length == 0)
            {
                return EmptyResult(img1, img2);
            }

            var sorted =
                matches
                    .OrderBy(m => m.Distance)
                    .ToList();

            var bestMatches =
                sorted
                    .Take(
                        Math.Min(
                            300,
                            sorted.Count))
                    .ToList();

            var inliers =
                FilterByHomography(
                    kp1,
                    kp2,
                    bestMatches);

            var resultImg =
                new Mat();

            Cv2.DrawMatches(
                img1,
                kp1,
                img2,
                kp2,
                inliers.ToArray(),
                resultImg,
                Scalar.Green,
                Scalar.Red,
                null,
                DrawMatchesFlags.Default);

            var matchData =
                inliers
                    .Select(m => new MatchingData
                    {
                        Keypoint1Index =
                            m.QueryIdx,

                        Keypoint2Index =
                            m.TrainIdx,

                        Distance =
                            m.Distance,

                        Confidence =
                            1.0f /
                            (1.0f + m.Distance)
                    })
                    .ToList();

            return new MatchResult
            {
                ResultImage = resultImg,
                Matches = matchData,
                Inliers = inliers.Count
            };
        }

        private static void ConvertToGray(
            Mat source,
            Mat destination)
        {
            if (source == null ||
                source.Empty())
            {
                throw new ArgumentException(
                    "Исходное изображение пустое.");
            }

            if (source.Channels() == 1)
            {
                source.CopyTo(destination);
            }
            else if (source.Channels() == 3)
            {
                Cv2.CvtColor(
                    source,
                    destination,
                    ColorConversionCodes.BGR2GRAY);
            }
            else if (source.Channels() == 4)
            {
                Cv2.CvtColor(
                    source,
                    destination,
                    ColorConversionCodes.BGRA2GRAY);
            }
            else
            {
                throw new InvalidOperationException(
                    "Неподдерживаемое количество каналов.");
            }
        }

        private static MatchResult EmptyResult(
            Mat img1,
            Mat img2)
        {
            var resultImg = new Mat();

            if (img1 != null &&
                !img1.Empty() &&
                img2 != null &&
                !img2.Empty())
            {
                Cv2.HConcat(
                    img1,
                    img2,
                    resultImg);
            }
            else if (img1 != null &&
                     !img1.Empty())
            {
                resultImg = img1.Clone();
            }

            return new MatchResult
            {
                ResultImage = resultImg,
                Matches = new List<MatchingData>(),
                Inliers = 0
            };
        }

        private static List<DMatch> FilterByHomography(
            KeyPoint[] kp1,
            KeyPoint[] kp2,
            List<DMatch> matches)
        {
            if (matches == null ||
                matches.Count < 4)
            {
                return matches ??
                       new List<DMatch>();
            }

            var srcPts =
                matches
                    .Select(
                        m => kp1[m.QueryIdx].Pt)
                    .ToArray();

            var dstPts =
                matches
                    .Select(
                        m => kp2[m.TrainIdx].Pt)
                    .ToArray();

            using var srcMat =
                Mat.FromArray(srcPts);

            using var dstMat =
                Mat.FromArray(dstPts);

            using var mask =
                new Mat();

            try
            {
                using var homography =
                    Cv2.FindHomography(
                        srcMat,
                        dstMat,
                        HomographyMethods.Ransac,
                        3.0,
                        mask,
                        2000,
                        0.99);

                if (homography == null ||
                    homography.Empty() ||
                    mask.Empty())
                {
                    return new List<DMatch>();
                }

                var result =
                    new List<DMatch>();

                for (int i = 0;
                     i < matches.Count;
                     i++)
                {
                    if (mask.At<byte>(i, 0) != 0)
                    {
                        result.Add(matches[i]);
                    }
                }

                return result;
            }
            catch
            {
                return matches;
            }
        }
    }

    #endregion

    #region Geometry

    internal static class GeometryHelper
    {
        public static int CountInliers(
            KeyPoint[] kp1,
            KeyPoint[] kp2,
            List<DMatch> matches)
        {
            if (matches == null ||
                matches.Count < 4)
            {
                return 0;
            }

            var src =
                matches
                    .Select(
                        m =>
                            kp1[m.QueryIdx].Pt)
                    .ToArray();

            var dst =
                matches
                    .Select(
                        m =>
                            kp2[m.TrainIdx].Pt)
                    .ToArray();

            using Mat srcMat =
                Mat.FromArray(src);

            using Mat dstMat =
                Mat.FromArray(dst);

            using Mat mask =
                new Mat();

            try
            {
                using Mat homography =
                    Cv2.FindHomography(
                        srcMat,
                        dstMat,
                        HomographyMethods.Ransac,
                        5.0,
                        mask,
                        2000,
                        0.995);

                if (homography == null ||
                    homography.Empty() ||
                    mask.Empty())
                {
                    return 0;
                }

                int inliers = 0;

                for (int i = 0;
                     i < matches.Count;
                     i++)
                {
                    if (mask.At<byte>(
                            i,
                            0) != 0)
                    {
                        inliers++;
                    }
                }

                return inliers;
            }
            catch (Exception ex)
            {
                Debug.WriteLine(
                    $"RANSAC error: {ex.Message}");

                return 0;
            }
        }

        public static int CountInliers(
            float[,] kp1,
            float[,] kp2,
            List<(int idx1, int idx2, float confidence)> matches)
        {
            if (matches == null ||
                matches.Count < 4)
            {
                return 0;
            }

            var src =
                matches
                    .Select(
                        m =>
                            new Point2f(
                                kp1[m.idx1, 0],
                                kp1[m.idx1, 1]))
                    .ToArray();

            var dst =
                matches
                    .Select(
                        m =>
                            new Point2f(
                                kp2[m.idx2, 0],
                                kp2[m.idx2, 1]))
                    .ToArray();

            using Mat srcMat =
                Mat.FromArray(src);

            using Mat dstMat =
                Mat.FromArray(dst);

            using Mat mask =
                new Mat();

            try
            {
                using Mat homography =
                    Cv2.FindHomography(
                        srcMat,
                        dstMat,
                        HomographyMethods.Ransac,
                        5.0,
                        mask,
                        2000,
                        0.995);

                if (homography == null ||
                    homography.Empty() ||
                    mask.Empty())
                {
                    return 0;
                }

                int inliers = 0;

                for (int i = 0;
                     i < matches.Count;
                     i++)
                {
                    if (mask.At<byte>(
                            i,
                            0) != 0)
                    {
                        inliers++;
                    }
                }

                return inliers;
            }
            catch
            {
                return 0;
            }
        }
    }

    #endregion

    #region SuperGlue

    public class SuperGlueAlgorithm : IMatchingAlgorithm
    {
        private InferenceSession _superPointSession;
        private InferenceSession _superGlueSession;

        private bool _loaded;

        private const float MATCH_THRESHOLD = 0.2f;

        private const int DESCRIPTOR_DIM = 256;

        private class SuperGlueMatch
        {
            public int Idx1 { get; set; }

            public int Idx2 { get; set; }

            public float Confidence { get; set; }
        }

        public SuperGlueAlgorithm()
        {
            TryLoadModels();
        }

        private void TryLoadModels()
        {
            try
            {
                string basePath =
                    AppDomain.CurrentDomain.BaseDirectory;

                string spPath =
                    Path.Combine(
                        basePath,
                        "models",
                        "superpoint_v1.onnx");

                string sgPath =
                    Path.Combine(
                        basePath,
                        "models",
                        "superglue_outdoor_sim_int32.onnx");

                if (!File.Exists(spPath) ||
                    !File.Exists(sgPath))
                {
                    _loaded = false;

                    Debug.WriteLine(
                        "SuperGlue models not found.");

                    return;
                }

                using var options =
                    new SessionOptions();

                options.GraphOptimizationLevel =
                    GraphOptimizationLevel.ORT_ENABLE_ALL;

                _superPointSession =
                    new InferenceSession(
                        spPath,
                        options);

                _superGlueSession =
                    new InferenceSession(
                        sgPath,
                        options);

                _loaded = true;

                Debug.WriteLine(
                    "SuperPoint + SuperGlue loaded.");
            }
            catch (Exception ex)
            {
                _loaded = false;

                _superPointSession?.Dispose();
                _superGlueSession?.Dispose();

                _superPointSession = null;
                _superGlueSession = null;

                Debug.WriteLine(
                    "SuperGlue disabled: " +
                    ex.Message);
            }
        }

        public MatchResult Match(
            Mat img1,
            Mat img2)
        {
            if (!_loaded)
            {
                Debug.WriteLine(
                    "SuperGlue unavailable. SIFT fallback.");

                MatchResult result =
                    new SiftAlgorithm().Match(
                        img1,
                        img2);

                if (result.ResultImage != null)
                {
                    Cv2.PutText(
                        result.ResultImage,
                        "SuperGlue unavailable - SIFT fallback",
                        new OpenCvSharp.Point(
                            10,
                            55),
                        HersheyFonts.HersheySimplex,
                        0.6,
                        Scalar.Orange,
                        2);
                }

                return result;
            }

            try
            {
                using Mat gray1 =
                    MainWindow.ToGray(img1);

                using Mat gray2 =
                    MainWindow.ToGray(img2);

                gray1.ConvertTo(
                    gray1,
                    MatType.CV_32F,
                    1.0 / 255.0);

                gray2.ConvertTo(
                    gray2,
                    MatType.CV_32F,
                    1.0 / 255.0);

                var sp1 =
                    RunSuperPoint(gray1);

                var sp2 =
                    RunSuperPoint(gray2);

                if (sp1.keypoints.GetLength(0) == 0 ||
                    sp2.keypoints.GetLength(0) == 0)
                {
                    return MainWindow.EmptyResult(
                        img1,
                        img2,
                        "SuperPoint: no keypoints");
                }

                var glue =
                    RunSuperGlue(
                        sp1.keypoints,
                        sp1.descriptors,
                        sp1.scores,
                        sp2.keypoints,
                        sp2.descriptors,
                        sp2.scores);

                var matches =
                    new List<SuperGlueMatch>();

                for (int i = 0;
                     i < glue.matches.Length;
                     i++)
                {
                    int j =
                        glue.matches[i];

                    float confidence =
                        glue.confidences[i];

                    if (j >= 0 &&
                        confidence >= MATCH_THRESHOLD &&
                        j < sp2.keypoints.GetLength(0))
                    {
                        matches.Add(
                            new SuperGlueMatch
                            {
                                Idx1 = i,
                                Idx2 = j,
                                Confidence =
                                    confidence
                            });
                    }
                }

                if (matches.Count == 0)
                {
                    return MainWindow.EmptyResult(
                        img1,
                        img2,
                        "SuperGlue: no matches");
                }

                int inliers =
                    GeometryHelper.CountInliers(
                        sp1.keypoints,
                        sp2.keypoints,
                        matches
                            .Select(
                                m =>
                                    (
                                        m.Idx1,
                                        m.Idx2,
                                        m.Confidence))
                            .ToList());

                Mat result =
                    VisualizeMatches(
                        img1,
                        img2,
                        sp1.keypoints,
                        sp2.keypoints,
                        matches);

                Cv2.PutText(
                    result,
                    $"SuperGlue: {matches.Count} matches, {inliers} inliers",
                    new OpenCvSharp.Point(
                        10,
                        30),
                    HersheyFonts.HersheySimplex,
                    0.7,
                    Scalar.Blue,
                    2);

                var data =
                    matches
                        .Select(
                            m =>
                                new MatchingData
                                {
                                    Keypoint1Index =
                                        m.Idx1,

                                    Keypoint2Index =
                                        m.Idx2,

                                    Distance =
                                        1.0f -
                                        m.Confidence,

                                    Confidence =
                                        m.Confidence
                                })
                        .ToList();

                return new MatchResult
                {
                    ResultImage = result,
                    Matches = data,
                    Inliers = inliers
                };
            }
            catch (Exception ex)
            {
                Debug.WriteLine(
                    "SuperGlue runtime error: " +
                    ex.Message);

                MatchResult result =
                    new SiftAlgorithm().Match(
                        img1,
                        img2);

                if (result.ResultImage != null)
                {
                    Cv2.PutText(
                        result.ResultImage,
                        "SuperGlue error - SIFT fallback",
                        new OpenCvSharp.Point(
                            10,
                            55),
                        HersheyFonts.HersheySimplex,
                        0.6,
                        Scalar.Orange,
                        2);
                }

                return result;
            }
        }

        private (
            float[,] keypoints,
            float[,] descriptors,
            float[] scores)
            RunSuperPoint(Mat image)
        {
            var input =
                new DenseTensor<float>(
                    new[]
                    {
                        1,
                        1,
                        image.Rows,
                        image.Cols
                    });

            for (int y = 0;
                 y < image.Rows;
                 y++)
            {
                for (int x = 0;
                     x < image.Cols;
                     x++)
                {
                    input[
                        0,
                        0,
                        y,
                        x] =
                        image.At<float>(
                            y,
                            x);
                }
            }

            var inputs =
                new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor(
                        "input",
                        input)
                };

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results =
                _superPointSession.Run(
                    inputs);

            var kpTensor =
                results
                    .First(
                        x =>
                            x.Name ==
                            "keypoints")
                    .AsTensor<float>();

            var descTensor =
                results
                    .First(
                        x =>
                            x.Name ==
                            "descriptors")
                    .AsTensor<float>();

            var scoreTensor =
                results
                    .First(
                        x =>
                            x.Name ==
                            "scores")
                    .AsTensor<float>();

            int count =
                kpTensor.Dimensions[1];

            count =
                Math.Min(
                    count,
                    2048);

            int descriptorDim =
                Math.Min(
                    DESCRIPTOR_DIM,
                    descTensor.Dimensions[2]);

            var keypoints =
                new float[count, 2];

            var descriptors =
                new float[
                    count,
                    DESCRIPTOR_DIM];

            var scores =
                new float[count];

            for (int i = 0;
                 i < count;
                 i++)
            {
                keypoints[i, 0] =
                    kpTensor[0, i, 0];

                keypoints[i, 1] =
                    kpTensor[0, i, 1];

                scores[i] =
                    scoreTensor[0, i];

                for (int d = 0;
                     d < descriptorDim;
                     d++)
                {
                    descriptors[i, d] =
                        descTensor[
                            0,
                            i,
                            d];
                }
            }

            return (
                keypoints,
                descriptors,
                scores);
        }

        private (
            int[] matches,
            float[] confidences)
            RunSuperGlue(
                float[,] kp1,
                float[,] desc1,
                float[] scores1,
                float[,] kp2,
                float[,] desc2,
                float[] scores2)
        {
            int n1 =
                kp1.GetLength(0);

            int n2 =
                kp2.GetLength(0);

            var kpTensor1 =
                CreateKeypointsTensor(
                    kp1,
                    n1);

            var kpTensor2 =
                CreateKeypointsTensor(
                    kp2,
                    n2);

            var descTensor1 =
                CreateDescriptorsTensor(
                    desc1,
                    n1);

            var descTensor2 =
                CreateDescriptorsTensor(
                    desc2,
                    n2);

            var scoresTensor1 =
                CreateScoresTensor(
                    scores1,
                    n1);

            var scoresTensor2 =
                CreateScoresTensor(
                    scores2,
                    n2);

            var inputs =
                new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor(
                        "keypoints0",
                        kpTensor1),

                    NamedOnnxValue.CreateFromTensor(
                        "keypoints1",
                        kpTensor2),

                    NamedOnnxValue.CreateFromTensor(
                        "descriptors0",
                        descTensor1),

                    NamedOnnxValue.CreateFromTensor(
                        "descriptors1",
                        descTensor2),

                    NamedOnnxValue.CreateFromTensor(
                        "scores0",
                        scoresTensor1),

                    NamedOnnxValue.CreateFromTensor(
                        "scores1",
                        scoresTensor2)
                };

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results =
                _superGlueSession.Run(
                    inputs);

            var matchTensor =
                results
                    .First(
                        x =>
                            x.Name ==
                            "matches0")
                    .AsTensor<long>();

            var confidenceTensor =
                results
                    .First(
                        x =>
                            x.Name ==
                            "matching_scores0")
                    .AsTensor<float>();

            int[] matches =
                new int[n1];

            float[] confidences =
                new float[n1];

            for (int i = 0;
                 i < n1;
                 i++)
            {
                matches[i] =
                    checked(
                        (int)matchTensor[
                            0,
                            i]);

                confidences[i] =
                    confidenceTensor[
                        0,
                        i];
            }

            return (
                matches,
                confidences);
        }

        private DenseTensor<float>
            CreateKeypointsTensor(
                float[,] kp,
                int count)
        {
            var tensor =
                new DenseTensor<float>(
                    new[]
                    {
                        1,
                        count,
                        2
                    });

            for (int i = 0;
                 i < count;
                 i++)
            {
                tensor[0, i, 0] =
                    kp[i, 0];

                tensor[0, i, 1] =
                    kp[i, 1];
            }

            return tensor;
        }

        private DenseTensor<float>
            CreateDescriptorsTensor(
                float[,] descriptors,
                int count)
        {
            var tensor =
                new DenseTensor<float>(
                    new[]
                    {
                        1,
                        count,
                        DESCRIPTOR_DIM
                    });

            for (int i = 0;
                 i < count;
                 i++)
            {
                for (int d = 0;
                     d < DESCRIPTOR_DIM;
                     d++)
                {
                    tensor[0, i, d] =
                        descriptors[i, d];
                }
            }

            return tensor;
        }

        private DenseTensor<float>
            CreateScoresTensor(
                float[] scores,
                int count)
        {
            var tensor =
                new DenseTensor<float>(
                    new[]
                    {
                        1,
                        count
                    });

            for (int i = 0;
                 i < count;
                 i++)
            {
                tensor[0, i] =
                    scores[i];
            }

            return tensor;
        }

        private Mat VisualizeMatches(
            Mat img1,
            Mat img2,
            float[,] kp1,
            float[,] kp2,
            List<SuperGlueMatch> matches)
        {
            Mat result =
                MainWindow.CreateSideBySide(
                    img1,
                    img2);

            foreach (var match in matches)
            {
                float confidence =
                    Math.Clamp(
                        match.Confidence,
                        0,
                        1);

                Scalar color =
                    new Scalar(
                        255 *
                        (1 - confidence),
                        0,
                        255 *
                        confidence);

                int x1 =
                    (int)kp1[
                        match.Idx1,
                        0];

                int y1 =
                    (int)kp1[
                        match.Idx1,
                        1];

                int x2 =
                    (int)kp2[
                        match.Idx2,
                        0] +
                    img1.Cols;

                int y2 =
                    (int)kp2[
                        match.Idx2,
                        1];

                Cv2.Circle(
                    result,
                    x1,
                    y1,
                    4,
                    color,
                    -1);

                Cv2.Circle(
                    result,
                    x2,
                    y2,
                    4,
                    color,
                    -1);

                Cv2.Line(
                    result,
                    x1,
                    y1,
                    x2,
                    y2,
                    color,
                    1);
            }

            return result;
        }
    }

    #endregion
}
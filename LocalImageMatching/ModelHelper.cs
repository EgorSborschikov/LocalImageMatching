using Microsoft.ML.OnnxRuntime;
using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Threading.Tasks;

namespace LocalImageMatching
{
    public static class ModelHelper
    {
        private static readonly string[] ModelUrls =
        {
            "https://raw.githubusercontent.com/lacie-life/SPSG-TRT/main/weights/superpoint_v1.onnx",
            "https://raw.githubusercontent.com/lacie-life/SPSG-TRT/main/weights/superglue_outdoor_sim_int32.onnx"
        };

        private static readonly string[] ModelNames =
        {
            "superpoint_v1.onnx",
            "superglue_outdoor_sim_int32.onnx"
        };

        public static async Task<bool>
            DownloadModelsAsync()
        {
            try
            {
                string modelsDir =
                    Path.Combine(
                        AppDomain.CurrentDomain.BaseDirectory,
                        "models");

                Directory.CreateDirectory(
                    modelsDir);

                using var client =
                    new HttpClient();

                client.Timeout =
                    TimeSpan.FromMinutes(5);

                bool success = true;

                for (int i = 0;
                     i < ModelUrls.Length;
                     i++)
                {
                    string path =
                        Path.Combine(
                            modelsDir,
                            ModelNames[i]);

                    if (File.Exists(path))
                    {
                        FileInfo info =
                            new FileInfo(path);

                        if (info.Length >
                            1024 * 1024)
                        {
                            Debug.WriteLine(
                                $"Модель уже существует: {ModelNames[i]}");

                            continue;
                        }

                        File.Delete(path);
                    }

                    try
                    {
                        Debug.WriteLine(
                            $"Скачивание {ModelNames[i]}...");

                        using HttpResponseMessage response =
                            await client.GetAsync(
                                ModelUrls[i]);

                        response.EnsureSuccessStatusCode();

                        byte[] data =
                            await response.Content
                                .ReadAsByteArrayAsync();

                        await File.WriteAllBytesAsync(
                            path,
                            data);

                        Debug.WriteLine(
                            $"Скачано: {ModelNames[i]} " +
                            $"({data.Length / 1024d / 1024d:F1} MB)");
                    }
                    catch (Exception ex)
                    {
                        Debug.WriteLine(
                            $"Ошибка скачивания " +
                            $"{ModelNames[i]}: {ex.Message}");

                        success = false;
                    }
                }

                return success;
            }
            catch (Exception ex)
            {
                Debug.WriteLine(
                    $"Ошибка загрузки моделей: {ex.Message}");

                return false;
            }
        }

        public static bool ValidateModels()
        {
            string modelsDir =
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "models");

            if (!Directory.Exists(modelsDir))
            {
                return false;
            }

            bool allFilesExist = true;

            foreach (string name in ModelNames)
            {
                string path =
                    Path.Combine(
                        modelsDir,
                        name);

                if (!File.Exists(path))
                {
                    Debug.WriteLine(
                        $"Модель отсутствует: {name}");

                    allFilesExist = false;

                    continue;
                }

                FileInfo info =
                    new FileInfo(path);

                if (info.Length <=
                    1024 * 1024)
                {
                    Debug.WriteLine(
                        $"Модель слишком маленькая: {name}");

                    allFilesExist = false;
                }
            }

            if (!allFilesExist)
            {
                return false;
            }

            try
            {
                string spPath =
                    Path.Combine(
                        modelsDir,
                        ModelNames[0]);

                using var options =
                    new SessionOptions();

                options.GraphOptimizationLevel =
                    GraphOptimizationLevel.ORT_ENABLE_BASIC;

                using var session =
                    new InferenceSession(
                        spPath,
                        options);

                Debug.WriteLine(
                    "SuperPoint ONNX успешно проверен.");

                
                return true;
            }
            catch (Exception ex)
            {
                Debug.WriteLine(
                    "SuperPoint ONNX несовместим с " +
                    "текущим ONNX Runtime:");

                Debug.WriteLine(
                    ex.Message);

                return false;
            }
        }
    }
}
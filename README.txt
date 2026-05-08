사용법
  # 설치
  pip install -r requirements.txt

  # 기본 사용 (현재 폴더의 TIF 파일 전부 처리)
  python main.py

  # 특정 파일 지정
  python main.py image1.tif image2.tif

  # 입력/출력 디렉토리 지정
  python main.py --input ./data --output ./results

  # 혼합
  python main.py file1.tif file2.tif --output ./my_results
import pandas as pd
from data_profiling import ProfileReport
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def convert_data(data, window_size = 5, target_size=3): #convert bộ dữ liệu
    i = 1
    while i<window_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i) #tạo cột dữ liệu mới, co2_1,co2_2,... chạy theo i, hàm shift để dịch các cột dữ liệu đằng sau -i đơn vị(dịch lên trên)
        i+=1
    i=0
    while i<target_size:
        data["target_{}".format(i)] = data["co2"].shift(-i-window_size) #tạo target_size cột target
        i+=1
    data = data.dropna(axis=0) #drop các hàng dữ liệu(axis=0) chứ dl NaN ở cuối
    return data

if __name__ == '__main__':
    window_size = 5
    target_size = 3
    data = pd.read_csv("co2.csv")
    # profile = ProfileReport(data, title = "Co2 report")
    # profile.to_file("Co2_report.html")

    data["time"] = pd.to_datetime(data["time"], yearfirst= True) #convert cột time về dạng datetime
    data["co2"]=data["co2"].interpolate()

    data = convert_data(data,window_size,target_size)

    targets = ["target_{}".format(i) for i in  range(target_size)]
    x = data.drop(["time"]+targets, axis = 1)
    y = data[targets]

    train_size = 0.8 #tạo kích thước tập train
    num_of_samples = len(x)
    x_train = x[:int(num_of_samples*train_size)] #bộ train chạy từ đầu đến sample cuối cùng trong khoảng 80% nửa đầu bộ dl
    y_train = y[:int(num_of_samples*train_size)]
    x_test = x[int(num_of_samples*train_size):]#Bộ test chạy từ sample tiếp theo đến sample cuối trong bộ dl(20%)
    y_test = y[int(num_of_samples*train_size):]

    models = [LinearRegression() for _ in range(target_size)]
    for idx, model in enumerate(models):
        model.fit(x_train, y_train["target{}".format(idx)])
        y_predict = model.predict(x_test)


    # print("MAE: {}".format(mean_absolute_error(y_test, y_predict)))
    # print("MSE: {}".format(mean_squared_error(y_test, y_predict)))
    # print("R2: {}".format(r2_score(y_test, y_predict)))

    # # fig,ax = plt.subplots() #vẽ sơ đồ 3 đường thể hiện 3 dl bên dưới, dữ nguyên data[time] để làm trục Ox, thêm đoạn sau để chia đường thành các phần khác nhau tượng trưng cho train, test, predict
    # # ax.plot(data["time"][:int(num_of_samples*train_size)],y_train, label="train")
    # # ax.plot(data["time"][int(num_of_samples*train_size):],y_test, label="test")
    # # ax.plot(data["time"][int(num_of_samples*train_size):],y_predict, label="prediction")
    # # ax.set_xlabel("Time")
    # # ax.set_ylabel("Co2")
    # # ax.legend() #chú thích tên của các đường dữ liệu
    # # ax.grid() #vẽ khung
    # # plt.show()
    #
    fake_sample = [369, 401, 401.7, 412, 458]
    for i in range(10):
        prediction = model.predict([fake_sample])
        print(prediction)


